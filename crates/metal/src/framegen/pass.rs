//! Compute passes over pictures, and the images they keep between them.

use ash::vk;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use super::description;
use crate::gpu::{self, Gpu, GpuImage};
use crate::swapchain::BackingImageLease;

/// What a binding is given for one recording.
#[derive(Clone, Copy)]
pub(super) enum Bound {
    Image(vk::ImageView, vk::ImageLayout),
    /// A part of a buffer: where it starts and its size.
    Uniform(vk::Buffer, u64, u64),
    /// A whole buffer that is written.
    Storage(vk::Buffer),
    Sampler,
}

/// An image of `levels` for passes to write and read, always in `GENERAL`.
pub(super) fn keep(
    gpu: &'static Gpu,
    format: vk::Format,
    (width, height): (u32, u32),
    levels: u32,
) -> Result<Arc<BackingImageLease>, String> {
    let usage = gpu::USAGE_SHADER_READ | gpu::USAGE_SHADER_WRITE;
    let image = gpu.create_image(&gpu::ImageDescription {
        levels,
        ..description(format, width, height, usage)
    })?;
    Ok(BackingImageLease::new(gpu, image))
}

/// Views of one level each of an image, first to last.
pub(super) struct Levels {
    gpu: &'static Gpu,
    pub(super) views: Vec<vk::ImageView>,
}

impl Levels {
    pub(super) fn new(gpu: &'static Gpu, image: &GpuImage, levels: u32) -> Result<Self, String> {
        let mut made = Self {
            gpu,
            views: Vec::with_capacity(levels as usize),
        };
        for level in 0..levels {
            let info = vk::ImageViewCreateInfo::default()
                .image(image.image)
                .view_type(vk::ImageViewType::TYPE_2D)
                .format(image.format)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    base_mip_level: level,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                });
            // SAFETY: a level of a live image of this device's.
            let view = unsafe { gpu.device.create_image_view(&info, None) }
                .map_err(|error| format!("vkCreateImageView failed with {error:?}"))?;
            made.views.push(view);
        }
        Ok(made)
    }
}

impl Drop for Levels {
    /// No work using the views is pending.
    fn drop(&mut self) {
        for &view in &self.views {
            // SAFETY: a view of this device's that no pending work refers to.
            unsafe { self.gpu.device.destroy_image_view(view, None) };
        }
    }
}

/// Fill every level of `image`. Zeros are the same bits in every format.
///
/// # Safety
///
/// Recording into `command_buffer`, with all work before waited for; `image`
/// is a live color image in `GENERAL`.
pub(super) unsafe fn clear(
    device: &ash::Device,
    command_buffer: vk::CommandBuffer,
    image: &GpuImage,
    float32: [f32; 4],
) {
    let ranges = [vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: vk::REMAINING_MIP_LEVELS,
        base_array_layer: 0,
        layer_count: 1,
    }];
    // SAFETY: as the caller promises.
    unsafe {
        device.cmd_clear_color_image(
            command_buffer,
            image.image,
            vk::ImageLayout::GENERAL,
            &vk::ClearColorValue { float32 },
            &ranges,
        );
    }
}

/// A shader, and the descriptor sets of its recordings. Its only sampler is
/// linear, and stays within the picture.
pub(super) struct Pass {
    gpu: &'static Gpu,
    bindings: Vec<(u32, vk::DescriptorType)>,
    sampler: vk::Sampler,
    pipeline_layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
    pool: vk::DescriptorPool,
    /// One for each recording that may be pending, used in turn.
    sets: Vec<vk::DescriptorSet>,
    recorded: AtomicUsize,
}

impl Pass {
    /// `push` bytes of push constants; `pending` recordings may wait for the
    /// GPU at once.
    pub(super) fn new(
        gpu: &'static Gpu,
        code: &[u8],
        name: &str,
        bindings: &[(u32, vk::DescriptorType)],
        push: usize,
        pending: usize,
    ) -> Result<Self, String> {
        let device = &gpu.device;
        let words = ash::util::read_spv(&mut std::io::Cursor::new(code))
            .map_err(|error| format!("{name} is not SPIR-V: {error}"))?;
        let set_layout =
            gpu.descriptor_set_layout(bindings, vk::ShaderStageFlags::COMPUTE, false)?;
        let set_layouts = vec![set_layout; pending];
        let push = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(push as u32)];
        let mut info = vk::PipelineLayoutCreateInfo::default().set_layouts(&set_layouts[..1]);
        if push[0].size > 0 {
            info = info.push_constant_ranges(&push);
        }
        // SAFETY: a well-formed create info on this live device.
        let pipeline_layout = unsafe { device.create_pipeline_layout(&info, None) }
            .map_err(|error| format!("vkCreatePipelineLayout failed with {error:?}"))?;
        let pipeline_layout = gpu::Guard::new(pipeline_layout, |layout| {
            // SAFETY: a layout of this device's that nothing uses yet.
            unsafe { device.destroy_pipeline_layout(layout, None) };
        });
        let module = gpu.create_shader_module(&words, name)?;
        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(module)
            .name(c"main");
        let info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(*pipeline_layout);
        // SAFETY: every borrowed structure lives across the call.
        let pipeline =
            unsafe { device.create_compute_pipelines(gpu.pipeline_cache(), &[info], None) };
        // SAFETY: a pipeline keeps nothing of the module it was made from.
        unsafe { device.destroy_shader_module(module, None) };
        let pipeline = pipeline
            .map_err(|(_, error)| format!("vkCreateComputePipelines failed with {error:?}"))?[0];
        let pipeline = gpu::Guard::new(pipeline, |pipeline| {
            // SAFETY: a pipeline of this device's, never bound.
            unsafe { device.destroy_pipeline(pipeline, None) };
        });
        let sizes: Vec<_> = bindings
            .iter()
            .map(|&(_, ty)| {
                vk::DescriptorPoolSize::default()
                    .ty(ty)
                    .descriptor_count(pending as u32)
            })
            .collect();
        let info = vk::DescriptorPoolCreateInfo::default()
            .max_sets(pending as u32)
            .pool_sizes(&sizes);
        // SAFETY: a well-formed create info on this live device.
        let pool = unsafe { device.create_descriptor_pool(&info, None) }
            .map_err(|error| format!("vkCreateDescriptorPool failed with {error:?}"))?;
        let pool = gpu::Guard::new(pool, |pool| {
            // SAFETY: a pool of this device's; its sets go with it.
            unsafe { device.destroy_descriptor_pool(pool, None) };
        });
        let allocate = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(*pool)
            .set_layouts(&set_layouts);
        // SAFETY: the pool was sized for exactly these sets.
        let sets = unsafe { device.allocate_descriptor_sets(&allocate) }
            .map_err(|error| format!("vkAllocateDescriptorSets failed with {error:?}"))?;
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(vk::Filter::LINEAR)
            .min_filter(vk::Filter::LINEAR)
            .address_mode_u(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .address_mode_v(vk::SamplerAddressMode::CLAMP_TO_EDGE)
            .max_lod(vk::LOD_CLAMP_NONE);
        // SAFETY: a well-formed create info on this live device.
        let sampler = unsafe { device.create_sampler(&info, None) }
            .map_err(|error| format!("vkCreateSampler failed with {error:?}"))?;
        Ok(Self {
            gpu,
            bindings: bindings.to_vec(),
            sampler,
            pipeline_layout: pipeline_layout.take(),
            pipeline: pipeline.take(),
            pool: pool.take(),
            sets,
            recorded: AtomicUsize::new(0),
        })
    }

    /// Run `groups` workgroups with `bound` at the pass's bindings, in the
    /// order they were given in.
    ///
    /// # Safety
    ///
    /// Recording into `command_buffer`, with fewer earlier recordings of
    /// this pass still pending than it was made for; everything bound is
    /// live, and every image in its layout.
    pub(super) unsafe fn record(
        &self,
        command_buffer: vk::CommandBuffer,
        bound: &[Bound],
        push: &[u8],
        [across, down, deep]: [u32; 3],
    ) {
        assert_eq!(bound.len(), self.bindings.len());
        let set = self.sets[self.recorded.fetch_add(1, Ordering::Relaxed) % self.sets.len()];
        let sampler = vk::DescriptorImageInfo::default().sampler(self.sampler);
        let infos: Vec<_> = bound
            .iter()
            .map(|&bound| {
                let (mut image, mut buffer) = (sampler, vk::DescriptorBufferInfo::default());
                match bound {
                    Bound::Image(view, layout) => {
                        image = image.image_view(view).image_layout(layout)
                    }
                    Bound::Uniform(from, offset, range) => {
                        buffer = buffer.buffer(from).offset(offset).range(range);
                    }
                    Bound::Storage(from) => buffer = buffer.buffer(from).range(vk::WHOLE_SIZE),
                    Bound::Sampler => {}
                }
                ([image], [buffer])
            })
            .collect();
        let writes: Vec<_> = infos
            .iter()
            .zip(&self.bindings)
            .map(|((image, buffer), &(binding, ty))| {
                let write = vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .dst_binding(binding)
                    .descriptor_type(ty);
                match ty {
                    vk::DescriptorType::UNIFORM_BUFFER | vk::DescriptorType::STORAGE_BUFFER => {
                        write.buffer_info(buffer)
                    }
                    _ => write.image_info(image),
                }
            })
            .collect();
        let compute = vk::PipelineBindPoint::COMPUTE;
        let device = &self.gpu.device;
        // SAFETY: as the caller promises.
        unsafe {
            device.update_descriptor_sets(&writes, &[]);
            device.cmd_bind_pipeline(command_buffer, compute, self.pipeline);
            device.cmd_bind_descriptor_sets(
                command_buffer,
                compute,
                self.pipeline_layout,
                0,
                &[set],
                &[],
            );
            if !push.is_empty() {
                device.cmd_push_constants(
                    command_buffer,
                    self.pipeline_layout,
                    vk::ShaderStageFlags::COMPUTE,
                    0,
                    push,
                );
            }
            device.cmd_dispatch(command_buffer, across, down, deep);
        }
    }
}

impl Drop for Pass {
    /// No work using the pass is pending.
    fn drop(&mut self) {
        let device = &self.gpu.device;
        // SAFETY: objects of this device's that no pending work refers to.
        unsafe {
            device.destroy_pipeline(self.pipeline, None);
            device.destroy_pipeline_layout(self.pipeline_layout, None);
            device.destroy_descriptor_pool(self.pool, None);
            device.destroy_sampler(self.sampler, None);
        }
    }
}

#[cfg(test)]
pub(super) mod tests {
    /// The bindings a shader declares, by its `OpDecorate`s.
    pub(crate) fn declared(code: &[u8]) -> Vec<u32> {
        const DECORATE: u32 = 71;
        const BINDING: u32 = 33;
        let words = ash::util::read_spv(&mut std::io::Cursor::new(code)).expect("SPIR-V");
        let (mut at, mut found) = (5, Vec::new());
        while at < words.len() {
            let length = (words[at] >> 16) as usize;
            if words[at] & 0xffff == DECORATE && words[at + 2] == BINDING {
                found.push(words[at + 3]);
            }
            at += length;
        }
        found.sort_unstable();
        found
    }
}

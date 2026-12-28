// What the optical flow's search asks of a subgroup, asked of the whole
// workgroup: AMD's works only where subgroups are of 32 or 64.
shared uint group_value;

uint groupSum(uint value)
{
    groupMemoryBarrier(); barrier();
    if (gl_LocalInvocationIndex == 0u) group_value = 0u;
    groupMemoryBarrier(); barrier();
    atomicAdd(group_value, value);
    groupMemoryBarrier(); barrier();
    return group_value;
}

uint groupMin(uint value)
{
    groupMemoryBarrier(); barrier();
    if (gl_LocalInvocationIndex == 0u) group_value = 0xffffffffu;
    groupMemoryBarrier(); barrier();
    atomicMin(group_value, value);
    groupMemoryBarrier(); barrier();
    return group_value;
}

uint groupLaneCount() { return 64u; }

bool groupIsFirstLane() { return gl_LocalInvocationIndex == 0u; }

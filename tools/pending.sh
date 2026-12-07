#!/bin/sh
# List upstream work this branch does not have yet, for the daily check.
#
#   tools/pending.sh [branch]        (default: HEAD)
#
# Three lists:
# * commits on microlift/rosemary main not merged here;
# * open pull requests on microlift/rosemary by others, with [in] when their
#   commits' subjects are already here (picked by hand);
# * commits on QuadraHQ/rosemary-fork quadra-vr whose subject is not here and
#   whose short hash no "From QuadraHQ/rosemary-fork" line names.
#
# Needs git and an authenticated gh. Fetches into refs/pending/*, so it leaves
# branches and remotes alone.
set -eu
cd "$(dirname "$0")/.."

UPSTREAM=https://github.com/microlift/rosemary.git
QUADRA=https://github.com/QuadraHQ/rosemary-fork.git
QUADRA_BRANCH=quadra-vr
ME=$(gh api user --jq .login)
branch=${1:-HEAD}

git fetch -q "$UPSTREAM" "+main:refs/pending/upstream"
git fetch -q "$QUADRA" "+$QUADRA_BRANCH:refs/pending/quadra"

subjects=$(mktemp)
trap 'rm -f "$subjects"' EXIT
git log --format=%s "$branch" >"$subjects"
have_subject() { grep -qxF -- "$1" "$subjects"; }

echo "== microlift/rosemary main, not merged"
git log --no-merges --format='%h %as %an: %s' "$branch..refs/pending/upstream"

echo
echo "== microlift/rosemary open pull requests (not by $ME)"
gh pr list -R microlift/rosemary --state open --limit 200 \
    --json number,author,title,url \
    --jq ".[] | select(.author.login != \"$ME\") | \"\(.number)\t\(.author.login)\t\(.title)\"" |
    while IFS="$(printf '\t')" read -r number author title; do
        git fetch -q "$UPSTREAM" "+pull/$number/head:refs/pending/pr/$number" || continue
        state=new
        missing=0
        for commit in $(git log --format=%H "refs/pending/upstream..refs/pending/pr/$number"); do
            have_subject "$(git log -1 --format=%s "$commit")" || missing=1
        done
        [ "$missing" = 0 ] && state=in
        printf '[%s] #%s %s: %s\n' "$state" "$number" "$author" "$title"
    done

echo
echo "== QuadraHQ/rosemary-fork $QUADRA_BRANCH, not here"
picked=$(git log --format=%B "$branch" |
    sed -n 's/^From QuadraHQ\/rosemary-fork \([0-9a-f]\{7,\}\).*/\1/p')
git log --no-merges --format='%H%x09%s%x09%h %as %an' "refs/pending/upstream..refs/pending/quadra" |
    while IFS="$(printf '\t')" read -r hash subject line; do
        have_subject "$subject" && continue
        found=0
        for short in $picked; do
            case $hash in "$short"*) found=1 ;; esac
        done
        [ "$found" = 1 ] && continue
        printf '%s: %s\n' "$line" "$subject"
    done

#!/usr/bin/env bash
# Build once and update agent-brain on every host: binaries, service and hooks.
#
#   scripts/deploy.sh           deploy origin/main to every host that is behind
#   scripts/deploy.sh --check   read-only; show what each host runs
#
# Hosts are SSH names separated by spaces or newlines, the main instance first;
# `here` is this machine. They come from AGENT_BRAIN_DEPLOY_HOSTS, or else from
# ~/.config/agent-brain/deploy-hosts, where # starts a comment.
#
# The main instance goes first, so a client is never newer than its server.
# An unreachable client is skipped; run it again to catch that host up.
set -uo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1

HOSTS_FILE="${XDG_CONFIG_HOME:-$HOME/.config}/agent-brain/deploy-hosts"
SSH=(ssh -o BatchMode=yes -o ConnectTimeout=8)

die() { echo "deploy: $*" >&2; exit 1; }

hosts=${AGENT_BRAIN_DEPLOY_HOSTS:-}
[ -n "$hosts" ] || [ ! -f "$HOSTS_FILE" ] || hosts=$(sed 's/#.*//' "$HOSTS_FILE")
read -r -d '' -a HOSTS <<<"$hosts"
[ "${#HOSTS[@]}" -gt 0 ] || die "no hosts; list them in $HOSTS_FILE or AGENT_BRAIN_DEPLOY_HOSTS"
MAIN=${HOSTS[0]}

on_host() { # host command; stdin passes through
  if [ "$1" = here ]; then bash -c "$2"; else "${SSH[@]}" "$1" "$2"; fi
}

field() { sed -n "s/.*\b$2=\([^ ]*\).*/\1/p" <<<"$1"; }

host_status() { on_host "$1" 'bash -s -- status' <scripts/deploy-host.sh 2>/dev/null; }

verdict() { # status line
  [ -n "$1" ] || { echo unreachable; return; }
  local commit
  commit=$(field "$1" commit)
  if [ "$commit" = none ]; then echo "never deployed"
  elif [ "$commit" != "$TARGET" ]; then echo "behind (${commit:0:7})"
  elif [ "$(field "$1" files)" != ok ]; then echo "files changed"
  elif [ "$(field "$1" running)" != ok ]; then echo "service $(field "$1" running)"
  elif [ "$(field "$1" hooks)" != ok ]; then echo "hooks elsewhere"
  elif [ "$(field "$1" health)" != up ]; then echo "health $(field "$1" health)"
  else echo current; fi
}

show() {
  local row='%-8s %-18s %-13s %-13s %-13s %-8s %s\n' host s wanted
  # shellcheck disable=SC2059
  printf "$row" HOST STATUS AGENT-BRAIN MCP HOOKS SERVICE HEALTH
  for host in "${HOSTS[@]}"; do
    s=${STATUS[$host]}
    # shellcheck disable=SC2059
    printf "$row" "$host" "$(verdict "$s")" "$(field "$s" brain)" "$(field "$s" mcp)" \
      "$(field "$s" integrations)" "$(field "$s" running)" "$(field "$s" health)"
  done
  wanted=$(git archive "$TARGET" integrations | tar -x -C "$WORK" && cd "$WORK/integrations" &&
    find . -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -c1-12)
  echo "origin/main is ${TARGET:0:7}; its hooks are $wanted"
}

CHECK=0
case "${1:-}" in
  "") ;;
  --check) CHECK=1 ;;
  *) die "usage: scripts/deploy.sh [--check]" ;;
esac

WORK=$(mktemp -d) || exit 1
trap 'rm -rf "$WORK"' EXIT
git fetch -q origin main || die "cannot fetch origin/main"
TARGET=$(git rev-parse origin/main) || exit 1

declare -A STATUS
behind=0
for host in "${HOSTS[@]}"; do
  STATUS[$host]=$(host_status "$host")
  [ "$(verdict "${STATUS[$host]}")" = current ] || behind=1
done
show
[ "$CHECK" = 1 ] && exit "$behind"
[ "$behind" = 0 ] && { echo "every host is current"; exit 0; }
[ -n "${STATUS[$MAIN]}" ] || die "$MAIN is unreachable; not updating clients ahead of it"

[ "$(git rev-parse HEAD)" = "$TARGET" ] || die "HEAD is not origin/main; pull or switch to main first"
[ -z "$(git status --porcelain -uno)" ] || die "there are uncommitted changes"
[ -z "$(git ls-files -o --exclude-standard -- src tests integrations examples benches build.rs .cargo)" ] ||
  die "there are untracked source files"

echo "checking and building ${TARGET:0:7}"
# Debug checks and the release build take separate cargo locks, so overlap them.
just check >"$WORK/check.log" 2>&1 &
check_pid=$!
cargo build -q --release --locked
built=$?
wait "$check_pid" || { tail -n 60 "$WORK/check.log" >&2; die "checks failed"; }
[ "$built" = 0 ] || die "build failed"

payload="$WORK/payload"
mkdir -p "$payload/.local/bin" "$payload/.local/share" || exit 1
cp "${CARGO_TARGET_DIR:-target}"/release/{agent-brain,agent-brain-mcp} "$payload/.local/bin/" || exit 1
git archive "$TARGET" integrations | tar -x -C "$payload/.local/share" || exit 1
mv "$payload/.local/share/integrations" "$payload/.local/share/agent-brain-integrations" || exit 1
(cd "$payload" && find .local -type f -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >SHA256SUMS) || exit 1
cp scripts/deploy-host.sh "$payload/" || exit 1

skipped=()
for host in "${HOSTS[@]}"; do
  if [ -z "${STATUS[$host]}" ]; then skipped+=("$host"); continue; fi
  [ "$(verdict "${STATUS[$host]}")" = current ] && continue
  echo "$host:"
  # The stage is on the home filesystem and removed whatever the outcome.
  tar -C "$payload" -c . | on_host "$host" "bash -c '
    mkdir -p ~/.cache && stage=\$(mktemp -d ~/.cache/agent-brain-deploy.XXXXXX) || exit 1
    trap \"rm -rf \$stage\" EXIT
    tar -x -C \$stage && bash \$stage/deploy-host.sh apply \$stage $TARGET'" ||
    die "$host failed; stopped there"
done

if [ "${#skipped[@]}" -gt 0 ]; then
  echo "skipped (unreachable): ${skipped[*]}; run again when it is back"
fi
echo "deployed ${TARGET:0:7}. Open agent sessions keep their old MCP process until restarted."

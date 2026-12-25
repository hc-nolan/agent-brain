#!/usr/bin/env bash
# The per-host half of scripts/deploy.sh. Runs on the host being inspected or updated.
#
#   deploy-host.sh status                  read-only; prints key=value pairs on one line
#   deploy-host.sh apply <stage> <commit>  install a staged payload
#
# The payload mirrors $HOME and carries a SHA256SUMS with paths relative to it.
# Exit codes from apply: 0 done, 1 failed (old binaries running), 3 failed and
# the service needs attention.
set -uo pipefail

BIN="$HOME/.local/bin"
SHARE="$HOME/.local/share"
INTEGRATIONS="$SHARE/agent-brain-integrations"
RECORD="$SHARE/agent-brain-deploy"
BACKUPS="$SHARE/agent-brain-backups"
ENV_FILE="$HOME/.config/agent-brain/env"
SERVICE=agent-brain.service
LINKS=(
  "$HOME/.pi/agent/extensions/agent-brain:$INTEGRATIONS/pi/agent-brain"
  "${XDG_CONFIG_HOME:-$HOME/.config}/opencode/plugins/agent-brain:$INTEGRATIONS/opencode/agent-brain"
)

env_value() { # name default
  local value=""
  [ -f "$ENV_FILE" ] && value=$(sed -n "s/^$1=//p" "$ENV_FILE" | tail -1)
  printf '%s' "${value:-$2}"
}

sha() { [ -f "$1" ] && sha256sum "$1" | cut -c1-12 || echo missing; }

tree_sha() {
  [ -d "$1" ] || { echo missing; return; }
  (cd "$1" && find . -name node_modules -prune -o -type f -print0 | LC_ALL=C sort -z |
    xargs -0 -r sha256sum | sha256sum | cut -c1-12)
}

health() {
  curl -fsS -m 5 "http://$(env_value AGENT_BRAIN_HOST 127.0.0.1):$(env_value AGENT_BRAIN_PORT 4319)/health" 2>/dev/null
}

# up | no-remote (a gateway that cannot reach its main instance) | down
health_state() {
  local body
  body=$(health) || { echo down; return; }
  case "$body" in *'"ok":true'*) ;; *) echo down; return ;; esac
  case "$body" in
    *'"gateway":true'*) case "$body" in *'"remoteReachable":true'*) echo up ;; *) echo no-remote ;; esac ;;
    *) echo up ;;
  esac
}

wait_health() {
  local state=down i
  for i in $(seq 30); do
    state=$(health_state)
    [ "$state" = up ] && break
    sleep 1
  done
  echo "$state"
}

running_sha() {
  local pid
  pid=$(systemctl --user show -p MainPID --value "$SERVICE" 2>/dev/null)
  if [ -n "$pid" ] && [ "$pid" != 0 ]; then
    sha256sum "/proc/$pid/exe" 2>/dev/null | cut -c1-12
  fi
}

hook_dirs() {
  grep -o "/[^' \"]*/claude/agent-brain-hook\.mjs" "$HOME/.claude/settings.json" 2>/dev/null |
    sort -u | sed 's|/claude/agent-brain-hook\.mjs$||'
}

# ok when Claude, Pi and OpenCode all load the deployed copy.
hooks_state() {
  local pair link
  [ "$(hook_dirs)" = "$INTEGRATIONS" ] || { echo elsewhere; return; }
  for pair in "${LINKS[@]}"; do
    link=${pair%%:*}
    if [ -L "$link" ] && [ "$(readlink "$link")" != "${pair#*:}" ]; then echo elsewhere; return; fi
  done
  echo ok
}

status() {
  local commit=none files=unrecorded running dir
  if [ -f "$RECORD/COMMIT" ]; then
    commit=$(cat "$RECORD/COMMIT")
    (cd "$HOME" && sha256sum --quiet -c "$RECORD/SHA256SUMS") >/dev/null 2>&1 && files=ok || files=modified
  fi
  running=$(running_sha)
  if [ -z "$running" ]; then running=down
  elif [ "$running" = "$(sha "$BIN/agent-brain")" ]; then running=ok
  else running=stale; fi
  dir=$(hook_dirs | head -1)
  echo "commit=$commit files=$files running=$running hooks=$(hooks_state) health=$(health_state)" \
    "brain=$(sha "$BIN/agent-brain") mcp=$(sha "$BIN/agent-brain-mcp") integrations=$(tree_sha "${dir:-/nonexistent}")"
}

# A hook opens the store itself while the daemon is down, so compare after copying.
backup_store() { # destination
  local root try file ok
  root=$(env_value AGENT_BRAIN_ROOT "$SHARE/agent-brain")
  [ -d "$root" ] || return 0
  for try in 1 2 3; do
    rm -rf "$1" && mkdir -p "$1" || return 1
    ok=1
    while IFS= read -r -d '' file; do
      cp -p "$file" "$1/" && cmp -s "$file" "$1/${file##*/}" || ok=0
    done < <(find "$root" -maxdepth 1 -type f ! -name '*.bak-*' -print0)
    [ "$ok" = 1 ] && return 0
    sleep 1
  done
  return 1
}

swap_in() { # source directory holding both binaries
  local b
  for b in agent-brain agent-brain-mcp; do
    install -m755 "$1/$b" "$BIN/$b.new" || return 1
  done
  for b in agent-brain agent-brain-mcp; do
    mv -f "$BIN/$b.new" "$BIN/$b" || return 1
  done
}

roll_back() { # backup directory
  echo "  restoring the previous binaries"
  systemctl --user stop "$SERVICE"
  if swap_in "$1/bin" && systemctl --user start "$SERVICE" && [ "$(wait_health)" != down ]; then
    echo "  the previous build is running again; store backup: $1/store"
    exit 1
  fi
  echo "  ROLLBACK FAILED: $SERVICE needs attention; backup: $1" >&2
  exit 3
}

install_binaries() { # stage commit
  local stage_bin="$1/.local/bin" backup state
  if cmp -s "$stage_bin/agent-brain" "$BIN/agent-brain" &&
    cmp -s "$stage_bin/agent-brain-mcp" "$BIN/agent-brain-mcp" &&
    [ "$(running_sha)" = "$(sha "$BIN/agent-brain")" ]; then
    echo "  binaries already current; no restart"
    return 0
  fi

  backup="$BACKUPS/deploy-$(date -u +%Y%m%dT%H%M%SZ)-${2:0:7}"
  mkdir -p "$backup/bin" && cp -p "$BIN/agent-brain" "$BIN/agent-brain-mcp" "$backup/bin/" ||
    { echo "  cannot back up the binaries; nothing changed" >&2; exit 1; }
  systemctl --user stop "$SERVICE" || { echo "  cannot stop $SERVICE; nothing changed" >&2; exit 1; }
  if ! backup_store "$backup/store"; then
    echo "  cannot get a clean copy of the store; starting the old build again" >&2
    systemctl --user start "$SERVICE" || exit 3
    exit 1
  fi
  echo "  backed up to $backup"

  swap_in "$stage_bin" || roll_back "$backup"
  systemctl --user start "$SERVICE" || roll_back "$backup"
  state=$(wait_health)
  [ "$state" = down ] && { echo "  the new build failed its health check" >&2; roll_back "$backup"; }
  echo "  restarted; health: $state"

  # Only this script's own backups are pruned.
  find "$BACKUPS" -maxdepth 1 -type d -name 'deploy-*' | LC_ALL=C sort | head -n -3 |
    while IFS= read -r old; do rm -rf "$old"; done
}

install_integrations() { # stage
  local source="$1/.local/share/agent-brain-integrations" file pair link
  mkdir -p "$INTEGRATIONS" || return 1
  # File by file, so a hook firing now finds either the old or the new script.
  while IFS= read -r -d '' file; do
    mkdir -p "$INTEGRATIONS/$(dirname "$file")" &&
      cp "$source/$file" "$INTEGRATIONS/$file.new" &&
      mv -f "$INTEGRATIONS/$file.new" "$INTEGRATIONS/$file" || return 1
  done < <(cd "$source" && find . -type f -print0)
  while IFS= read -r -d '' file; do
    [ -e "$source/$file" ] || rm -f "$INTEGRATIONS/$file"
  done < <(cd "$INTEGRATIONS" && find . -type f -print0)

  node "$INTEGRATIONS/claude/install-hooks.mjs" | sed 's/^/  /' || return 1
  # Repoint existing links only; a host without Pi or OpenCode stays without.
  for pair in "${LINKS[@]}"; do
    link=${pair%%:*}
    if [ -L "$link" ]; then ln -sfn "${pair#*:}" "$link" || return 1
    elif [ -e "$link" ]; then echo "  $link is a real directory; left alone" >&2; return 1; fi
  done
}

apply() { # stage commit
  local stage=$1 commit=$2 state
  (cd "$stage" && sha256sum --quiet -c SHA256SUMS) || { echo "  payload is damaged; nothing changed" >&2; exit 1; }
  command -v node >/dev/null || { echo "  node is missing; nothing changed" >&2; exit 1; }

  install_binaries "$stage" "$commit"
  install_integrations "$stage" || { echo "  binaries are updated, but the hooks are not" >&2; exit 1; }
  mkdir -p "$RECORD" && cp "$stage/SHA256SUMS" "$RECORD/" && echo "$commit" >"$RECORD/COMMIT" || exit 1

  state=$(wait_health)
  [ "$state" = up ] || { echo "  installed, but health is: $state" >&2; exit 3; }
}

case "${1:-}" in
  status) status ;;
  apply) apply "${2:?stage}" "${3:?commit}" ;;
  *) echo "usage: deploy-host.sh status | apply <stage> <commit>" >&2; exit 2 ;;
esac

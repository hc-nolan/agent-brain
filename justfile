# List the recipes.
default:
    @just --list

# Everything that must pass before a change is done.
check:
    cargo fmt --check
    cargo clippy -q --all-targets -- -D warnings
    cargo test -q
    node --test integrations/opencode/agent-brain.test.mjs

# Update agent-brain on the hosts in ~/.config/agent-brain/deploy-hosts. `just deploy --check` only looks.
deploy *args:
    scripts/deploy.sh {{args}}

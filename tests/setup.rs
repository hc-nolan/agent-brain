//! `agent-brain setup` as a whole, in a home of its own. PATH holds only node and
//! a stub systemctl, so the real user services are never touched.

mod common;

use common::TempDir;
use std::fs;
#[cfg(unix)]
use std::os::unix::fs::{PermissionsExt, symlink};
use std::path::{Path, PathBuf};
use std::process::{Command, Output};

fn stub_path(dir: &Path) -> PathBuf {
    let bin = dir.join("bin");
    fs::create_dir_all(&bin).unwrap();
    let node_name = if cfg!(windows) { "node.exe" } else { "node" };
    let node = std::env::split_paths(&std::env::var_os("PATH").unwrap())
        .map(|dir| dir.join(node_name))
        .find(|path| path.is_file())
        .expect("node is needed for the Claude Code adapter");
    #[cfg(unix)]
    symlink(node, bin.join("node")).unwrap();
    #[cfg(windows)]
    fs::copy(node, bin.join("node.exe")).unwrap();
    #[cfg(unix)]
    {
        let systemctl = bin.join("systemctl");
        fs::write(
            &systemctl,
            "#!/bin/sh\necho \"$@\" >>\"$HOME/systemctl.log\"\n[ \"$2\" != is-active ] || exit 3\n[ \"$2\" != enable ] || { echo refused >&2; exit 1; }\n",
        )
        .unwrap();
        fs::set_permissions(&systemctl, fs::Permissions::from_mode(0o755)).unwrap();
    }
    bin
}

fn setup(home: &Path, path: &Path, args: &[&str]) -> Output {
    let mut command = Command::new(env!("CARGO_BIN_EXE_agent-brain"));
    command
        .arg("setup")
        .args(args)
        .env_clear()
        .env("HOME", home)
        .env("PATH", path);
    #[cfg(windows)]
    {
        // Node's os.homedir() reads USERPROFILE, not HOME.
        command.env("USERPROFILE", home);
        for name in ["SystemRoot", "SystemDrive", "TEMP", "TMP"] {
            if let Some(value) = std::env::var_os(name) {
                command.env(name, value);
            }
        }
    }
    command.output().unwrap()
}

#[test]
fn sets_up_every_harness_found_and_can_run_again() {
    let dir = TempDir::new("setup");
    let home = dir.path().join("home");
    for config in [".claude", ".pi/agent", ".config/opencode"] {
        fs::create_dir_all(home.join(config)).unwrap();
    }
    let path = stub_path(dir.path());

    let first = setup(&home, &path, &["--yes", "--no-service"]);
    assert!(first.status.success(), "{first:?}");
    let env_file = home.join(".config/agent-brain/env");
    let env = fs::read_to_string(&env_file).unwrap();
    assert!(env.contains("AGENT_BRAIN_EMBED=hash"), "{env}");
    // JSON escapes Windows backslashes, so compare against the escaped path.
    let escaped = |value: &str| value.replace('\\', "\\\\");
    let claude = fs::read_to_string(home.join(".claude/settings.json")).unwrap();
    let integrations = home
        .join(".local")
        .join("share")
        .join("agent-brain-integrations");
    let hook = integrations.join("claude").join("agent-brain-hook.mjs");
    assert!(
        claude.contains(&escaped(hook.to_str().unwrap())),
        "{claude}"
    );
    // Windows runs from a copy, so that the installed programs can be updated.
    let installed = |built: &str| match cfg!(windows) {
        true => integrations
            .join("bin")
            .join(Path::new(built).file_name().unwrap()),
        false => PathBuf::from(built),
    };
    let mcp = fs::read_to_string(home.join(".claude.json")).unwrap();
    assert!(
        mcp.contains(&escaped(
            installed(env!("CARGO_BIN_EXE_agent-brain-mcp"))
                .to_str()
                .unwrap()
        )),
        "{mcp}"
    );
    assert_eq!(
        fs::read_to_string(integrations.join("binary"))
            .unwrap()
            .trim(),
        installed(env!("CARGO_BIN_EXE_agent-brain"))
            .to_str()
            .unwrap()
    );
    for link in [
        ".pi/agent/extensions/agent-brain",
        ".config/opencode/plugins/agent-brain",
    ] {
        assert!(home.join(link).join("index.ts").is_file(), "{link}");
    }
    #[cfg(unix)]
    assert!(!home.join("systemctl.log").exists());

    fs::write(&env_file, "AGENT_BRAIN_EMBED=none\n").unwrap();
    let again = setup(&home, &path, &["--yes", "--no-service"]);
    assert!(again.status.success(), "{again:?}");
    assert_eq!(
        fs::read_to_string(&env_file).unwrap(),
        "AGENT_BRAIN_EMBED=none\n"
    );
    assert_eq!(
        fs::read_to_string(home.join(".claude/settings.json")).unwrap(),
        claude
    );
}

#[cfg(unix)]
#[test]
fn reports_a_service_that_cannot_be_enabled() {
    let dir = TempDir::new("setup-service");
    let home = dir.path().join("home");
    fs::create_dir_all(home.join(".config/agent-brain")).unwrap();
    // Port 9 (discard) is not a daemon, whatever else this machine runs.
    fs::write(home.join(".config/agent-brain/env"), "AGENT_BRAIN_PORT=9\n").unwrap();
    let output = setup(&home, &stub_path(dir.path()), &["--yes"]);
    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("refused"), "{stderr}");
    let unit = fs::read_to_string(home.join(".config/systemd/user/agent-brain.service")).unwrap();
    assert!(
        unit.contains(&format!(
            "ExecStart=\"{}\" serve",
            env!("CARGO_BIN_EXE_agent-brain")
        )),
        "{unit}"
    );
}

#[test]
fn needs_a_terminal_unless_told_yes() {
    let dir = TempDir::new("setup-tty");
    let output = Command::new(env!("CARGO_BIN_EXE_agent-brain"))
        .arg("setup")
        .env("HOME", dir.path())
        .env("USERPROFILE", dir.path())
        .stdin(std::process::Stdio::null())
        .output()
        .unwrap();
    assert!(!output.status.success());
    assert!(!dir.path().join(".config").exists());
}

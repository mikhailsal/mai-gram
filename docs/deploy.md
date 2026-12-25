# Deploying mai-telegram

This describes a **manual, self-hosted** deployment of mai-telegram to a remote
server with `make deploy`. The workflow assumes a specific (but common) topology:

- the bots run on a remote host inside an **LXD system container**, and
- inside that container the app runs as a **nested Docker Compose** stack
  (compose service `mai-gram`).

`make deploy` uploads the checked-out Git commit after taking a backup, then
builds the image from a fresh copy of the uploaded files and restarts the bots.
File sync preserves the production config and database. The deploy reports the
uploaded source commit and the running Docker image ID. On startup, pending
migrations 10 and 11 rebuild the SQLite messages table and assign stable history
identifiers to existing rows. See
[Cutting a release](DEVELOPMENT.md#cutting-a-release) for the package version and
changelog workflow.

> If your topology is different (e.g. plain Docker on a bare host, no LXD), the
> ideas still apply but you'll want to adapt `scripts/deploy.sh`: the LXD
> snapshot/`lxc exec` parts are the LXD-specific bits.

## What is preserved (never overwritten / deleted)

These live only on the server and are excluded from the sync, so production
secrets and history are never clobbered by a deploy:

- `.env` — production bot tokens, proxy base URL/key, quiet hours, etc.
- `config/bots.toml` — your production bot roster (the repo only ships a small
  test config).
- `data/` — the SQLite DB (`mai_gram.db`), Chroma vectors, per-chat dirs, logs.

The deploy overlays uploaded files onto the app directory and preserves existing
directory permissions and server-only files. Docker builds from a separate clean
directory. Old files left in the app directory, including server-only source and
prompt files, stay on disk. The live config and data mounts still use the app
directory.

### Editing config without a rebuild

The `config/` directory is **bind-mounted** into the container
(`./config:/app/config:ro` in `docker-compose.yml`), so the bots read the live
on-disk files rather than a copy frozen into the image. After editing a config
file on the server you do **not** need a full rebuild:

- `config/models.toml` — picked up automatically (mtime polling, ~2s), no
  restart needed.
- `config/bots.toml` — read once at startup, so it needs a process restart:

  ```bash
  ssh <your-host> "sudo lxc exec <container> -- sh -c 'cd <app-dir> && docker compose restart mai-gram'"
  ```

(The image still bakes in a `config/` copy via the `Dockerfile` as a standalone
fallback; the bind mount overlays it at runtime.)

### Self-managed context in Docker

Bots with [`self_managed_context`](CONFIGURATION.md#self-managed-context) need a
sandbox that Docker's default profile forbids. Without it such bots create
ordinary chats and log a warning. To allow it, add this line to `.env` on the
server and recreate the container:

```bash
COMPOSE_FILE=docker-compose.yml:docker-compose.sandbox.yml
```

The extra file turns off Docker's seccomp and AppArmor filters for this
container, which weakens its isolation from the host. The model's commands stay
inside bubblewrap. They have no `/proc` there, so `<(...)` and `/dev/stdin` do
not work in the model's shell.

The file also limits the container to 512 processes. It sets no memory limit; add
`mem_limit` if people you do not trust use such a bot.

If the log still reports that bubblewrap cannot create a sandbox, the host itself
restricts user namespaces, for example through
`kernel.apparmor_restrict_unprivileged_userns` on Ubuntu 24.04 or the
configuration of an outer LXD container.

## Prerequisites

- `ssh <your-host>` works and the host has passwordless `sudo` (for `lxc`).
- The deploy machine needs Python 3 and rsync. The SSH host needs rsync. Both
  the SSH host and LXD container need Bash and GNU tar. The LXD container needs
  Docker Compose.

## First-time setup

```bash
cp deploy.env.example deploy.env   # then edit the values for your server
```

`deploy.env` is gitignored — keep your server's real hostnames/paths out of the
repo. The variables:

| Variable | Example | Meaning |
|----------|---------|---------|
| `DEPLOY_SSH_HOST` | `my-server` | SSH alias or `user@host` for the server |
| `DEPLOY_LXD_CONTAINER` | `mai-telegram` | LXD container running the bots |
| `DEPLOY_APP_DIR` | `/opt/mai-telegram` | app dir inside the container |
| `DEPLOY_STAGING_DIR` | `.deploy-staging/mai-telegram` | parent of temporary upload directories on the host |
| `DEPLOY_HDD_BACKUP_DIR` | `/var/backups/mai-telegram` | target-specific directory for `data/` tarballs |
| `DEPLOY_KEEP_BACKUPS` | `5` | pre-deploy snapshots and tarballs to retain, at least one |
| `DEPLOY_SNAPSHOT_TIMEOUT` | `300` | max seconds to wait for the LXD snapshot |
| `DEPLOY_ALLOW_DIRTY` | `0` | set to `1` to upload working-tree files instead of the Git archive |

## Deploy

Use a clean checkout of the intended commit. Confirm that **Checks** and
**Live provider** both passed for that commit in GitHub Actions. Run one
deployment at a time for each target.
Set a separate backup directory for each LXD target that shares the SSH host.

```bash
make deploy
```

What it does, in order:

1. **Pre-flight** — checks that the Git checkout is clean and prepares a Git
   archive of `HEAD`, then checks SSH and that the LXD container is `RUNNING`.
2. **Backup** —
   - `lxc snapshot <container> pre-deploy-<UTC>` — best-effort full-container
     snapshot (captures code + DB + Docker state) for instant rollback. The btrfs
     copy itself is instant, but on some hosts recording the snapshot can be slow
     (see [below](#why-the-lxd-snapshot-can-be-slow)); if it exceeds
     `DEPLOY_SNAPSHOT_TIMEOUT` it is abandoned and the deploy continues. The
     deploy reports whether the snapshot was actually captured.
   - a tar of the whole `data/` (taken with `mai-gram` stopped so the
     SQLite DB + Chroma are quiescent), pulled to
     `$DEPLOY_HDD_BACKUP_DIR/data-<UTC>.tar.gz` with a `.sha256`. This is the
     rollback artifact for the chat history. The deploy publishes the host
     archive and checksum after the transfer passes verification. If backup or
     staging fails or is interrupted before the app directory changes, the
     script attempts to restart the previous service.
3. **Sync** — rsync into a new host staging directory, then extract the upload
   into a clean build context inside LXD. Overlay the context onto the app
   directory to update deployed files and preserve existing directory permissions.
4. **Rebuild + restart** — confirm that Compose resolves the clean build context,
   build from it, then start the stack with the built image. The deploy attempts
   to remove both temporary directories on exit.
5. **Verify** — confirms `mai-gram` is `running` and scans the last log lines for
   `getUpdates` conflicts, `Unauthorized`, a missing API key, or tracebacks;
   fails with a rollback hint if the container or log check fails. After those
   checks pass, it prunes old pre-deploy snapshots and tarballs to
   `DEPLOY_KEEP_BACKUPS`. Send a Telegram message to verify the bot replies.

## Verify manually

```bash
ssh <your-host> "sudo lxc exec <container> -- docker logs mai-gram --tail 40"
ssh <your-host> "sudo lxc exec <container> -- sh -c 'cd <app-dir> && docker compose ps'"
```

Then send a message to one of the bots and confirm it replies.

## Rollback

The deploy prints the restore points it captured. Use the snapshot for a full
rollback when it is available.

**Instant full rollback** (code + DB + Docker state) — only if a snapshot was
captured this run:

```bash
ssh <your-host> 'sudo lxc stop <container> && \
    sudo lxc restore <container> pre-deploy-<UTC> && \
    sudo lxc start <container>'
```

**Restore chat history only** from the host tarball. On the host, verify the
checksum and copy the archive into LXD:

```bash
cd /var/backups/mai-telegram &&
    sudo sha256sum -c data-YYYYMMDDTHHMMSSZ.tar.gz.sha256 &&
    sudo lxc file push data-YYYYMMDDTHHMMSSZ.tar.gz mai-telegram/tmp/
```

Use the actual deployment timestamp and environment paths. Then stop the
service inside LXD, move the current `data/` aside to preserve it, and extract
into a fresh directory. Proceed to each step only after the previous one succeeds.

```bash
cd /opt/mai-telegram &&
    docker compose stop mai-gram &&
    mv -T data "data.before-restore-$(date -u +%Y%m%dT%H%M%SZ)" &&
    tar xzf /tmp/data-YYYYMMDDTHHMMSSZ.tar.gz &&
    docker compose start mai-gram &&
    docker compose ps mai-gram
```

List available restore points:

```bash
ssh <your-host> "sudo lxc info <container> | sed -n '/Snapshots:/,\$p'"
ssh <your-host> "ls -lh <backup-dir>/"
```

## How the backup works (and what the tarball is)

There are **two** independent pre-deploy artifacts, with very different cost and
guarantees:

1. **The `data/` tarball** — a `tar czf data-<UTC>.tar.gz` of the `data/`
   directory: the SQLite chat DB, Chroma vectors and per-chat dirs. To keep
   SQLite + Chroma internally consistent it's taken while the service is stopped,
   then pulled off the container to the host with a
   `sha256` checksum. The deploy stops if it cannot produce the backup. It is
   the primary rollback artifact for the chat history.

2. **The LXD snapshot** — a whole-container point-in-time image (code + DB +
   Docker layers). It's a btrfs copy-on-write snapshot, so it captures the
   *entire* container (often a few GB, mostly Docker images/build cache) without
   copying the data. It enables a one-command rollback of everything, not just
   `data/`. It's **best-effort** because it can be slow on a contended daemon.

### Why the LXD snapshot can be slow (and why the deploy submits it async)

The btrfs snapshot itself is **instant** (copy-on-write — no data is copied), and
the daemon-side operation typically finishes in ~1-2s. The trap is the *client*:
a foreground `lxc snapshot` **blocks waiting for the operation to complete**, and
on a contended LXD daemon that wait can hang for *minutes* even though the
snapshot is already done — and interrupting the hung client (e.g. with `timeout`)
can abort the operation, leaving no snapshot.

So the deploy doesn't run a blocking `lxc snapshot`. It **submits the snapshot as
an async daemon operation via the REST API** (`lxc query -X POST
/1.0/instances/<c>/snapshots`), which returns immediately, then **polls** for the
snapshot to appear (`lxc info`). The daemon owns the operation, so a slow client
can't stall the deploy and can't abort the snapshot. `DEPLOY_SNAPSHOT_TIMEOUT`
just bounds how long we poll before continuing best-effort.

If snapshots are *persistently* slow on your host even via the async path, the
daemon itself is likely degraded (e.g. a backlog of stuck operations after an
out-of-disk incident). The clean fix is to restart the LXD daemon
(`snap restart lxd`) to clear the backlog — but be aware that on some setups this
**stops running containers** and tears down custom bridges/routes, so wrap it in
a script that restarts the containers and re-applies any networking afterward
rather than running it bare.

## Notes

- This per-deploy backup is meant to *complement*, not replace, whatever
  scheduled host-level backups you run (e.g. periodic LXD auto-snapshots and
  off-box exports). Because mai-telegram's SQLite DB is a host-visible bind mount
  under the app dir's `data/`, a container snapshot/export already captures it —
  no separate database-dump job is required.

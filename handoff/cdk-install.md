# Install CDK on a new VM

CDK (`cdk`) is the team's tool for running jobs on the shared TPU clusters. This page takes an agent or a person from an empty machine to a working
`cdk`. It submits nothing. Written and tested 2026-12-27.

This repository is public: never add a login file, key or token to it.

## 1. What you need

- Linux on x86-64 and about 1 GB of free disk. No TPU.
- `gcloud`, `git`, `python3`, `gke-gcloud-auth-plugin`. The last one: `gcloud components install gke-gcloud-auth-plugin`, or the apt package
  `google-cloud-cli-gke-gcloud-auth-plugin` if gcloud came from apt.
- The owner at the keyboard for step 2.

## 2. Log in (owner)

```bash
gcloud auth login                       # downloads cdk and the recipes, reaches the clusters
gcloud auth application-default login   # what cdk itself uses
```

Both are needed. **Which account:** one that has access to the team's projects, normally the owner's own. The account a cloud VM comes with is not enough. A
separate agent account works only once it has been given access.

## 3. Install

```bash
git clone https://github.com/alisachen-google/my-tpu-inference.git ~/my-tpu-inference
bash ~/my-tpu-inference/handoff/install_cdk.sh
```

Repeat it until the last line is `CDK READY`. It never replaces anything that is already there; `--check` only checks. Then open a new shell.

| It installs | Where |
|---|---|
| the `cdk` program (it updates itself later) | `~/bin/cdk` |
| the wrapper `cdkx`, which adds the codes cdk demands from agents | `~/bin/cdkx` |
| the internal `cloud-devkit-recipes` repository. Recipes import `cdk.common`, `cdk.agentx` and others from it | `~/cloud-devkit` |
| one access file for each cdk cluster | `~/.config/cdk/kubeconfig` (default), `kubeconfig-cdkw8` (us-west8) |
| the team's skills, if Claude Code is used on this machine | `~/.claude/skills/cdk` |
| `PATH`, `KUBECONFIG`, `CDK_ROOT_DIR`, `CDK_DATA_DIR` | `~/.bashrc` |

The two main steps by hand:

```bash
mkdir -p ~/bin ~/.config/cdk
gcloud storage cp gs://cloud-devkit/cdk-vm-bootstrap/bin/cdk ~/bin/cdk && chmod 755 ~/bin/cdk

URL=$(gcloud source-manager repos describe cloud-devkit-recipes --region us-central1 --project cloud-tpu-inference-test --format='value(uris.gitHttps)')
git clone -c credential."https://*.*.sourcemanager.dev".helper=gcloud.sh "$URL" ~/cloud-devkit
```

Older instructions also copy a `~/.cdk.ini` and a repository key. Neither is needed: cdk no longer reads the first, and the owner's login replaces the second.

## 4. First commands

```bash
cdk agent-letter                    # the team's rules for agents: read all of it before anything else
cdkx usage -o json | head -c 300    # nodes of the default cluster
cdkx job list -o json               # your own jobs
cdkx recipe render simple-run-command RUN_CMD="echo hello" --no-color    # shows a job without submitting it
```

An agent's shell may not load `~/.bashrc`. Start each command with:

```bash
export PATH="$HOME/bin:$PATH" CDK_ROOT_DIR="$HOME/cloud-devkit" KUBECONFIG="$HOME/.config/cdk/kubeconfig"
```

For us-west8, change two settings together:

```bash
export KUBECONFIG="$HOME/.config/cdk/kubeconfig-cdkw8" CDK_CLUSTER=cloud-tpu-shared-capacity-cdk
```

The rules agents break most easily, from the letter as of 2026-12-27 (it changes, so read the current one):

- Tag every job `agent-jobs` plus your agent name. Never delete, restart, hide or tag a job you did not create.
- Never change `$USER`: cdk records it as the job's owner.
- No `kubectl` on cdk's jobs, and no direct access to its database.
- Do not ask for reserved nodes or set a queue unless a person told you to.
- Read results with `-o json` and check exit codes. When unsure, stop and ask.

## 5. When something fails

| What you see | Cause | Fix |
|---|---|---|
| `invalid_rapt`, `Failed to update cdk: ...`, or `cdkx: failed to parse ack codes` | the application default login has expired; expect this about once a day | the owner repeats the second command of step 2. Running jobs continue |
| `Request had insufficient authentication scopes` | there is no application default login, so cdk used the VM's own account | the second command of step 2 |
| `recipes repository, not readable as ...` | gcloud's active account has no access to it, often because it is the VM's own account | `gcloud auth login`, then check with `gcloud config get-value account` |
| `MISSING git-credential-gcloud.sh` | gcloud's own `bin` folder is not on `PATH`; the file is in there | add that folder to `PATH` |
| the clone asks for a user name | the `-c credential...` part is missing from the command | use the command of step 3 |
| `The --agent-code ack code is missing or wrong` | `cdk` was called directly | call `cdkx` |
| `context "gke_..." does not exist` | the cluster file is missing, or `KUBECONFIG` and `CDK_CLUSTER` name different clusters | run the installer again; set both together |
| the wrong cluster answers | `CDK_PROFILE` was set, which this version ignores | use `CDK_CLUSTER` |

## 6. What was tested

In an empty home folder on the old VM: the downloads, the clone, a second run, a run without a login, a run with only the VM's own account, both clusters,
and rendering a job. Our Muse Spark job renders identically from the fresh checkout and from the old VM's.

Not tested: the two `gcloud container clusters get-credentials` commands in the script, because the old VM uses hand-written files.

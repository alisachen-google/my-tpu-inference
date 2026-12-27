# Install CDK on a new VM

CDK (`cdk`) is the team's tool for running jobs on the shared TPU clusters. This page takes an agent or a person from an empty machine to a working
`cdk`. It submits nothing. Written and tested 2026-12-27.

This repository is public: never add a login file, key or token to it.

## 1. What you need

- Linux on x86-64 and about 1 GB of free disk. No TPU.
- `gcloud`, `git`, `python3`, `gke-gcloud-auth-plugin`. The last one: `gcloud components install gke-gcloud-auth-plugin`, or the apt package
  `google-cloud-cli-gke-gcloud-auth-plugin` if gcloud came from apt.
- The owner, for the login in section 2.

## 2. Log in (owner)

One login is enough. On this VM:

```bash
gcloud auth application-default login
```

It writes one file, `~/.config/gcloud/application_default_credentials.json`. cdk, the installer and the cluster access files all use it. `gcloud auth login` is
not needed for CDK.

**Which account:** one that has access to the team's projects, normally the owner's own. The account a cloud VM comes with is not enough. A separate agent
account works only once it has been given access.

**If this VM cannot log in** (no browser): the owner runs the same command on their own machine and puts the file at the same path here themselves, either
directly (`gcloud compute scp`) or through storage that only they can read, and then deletes any copy in between. On the VM: `chmod 600` the file. Treat it
like a password: whoever has it can act as the owner. Never paste it into a chat or commit it. If company rules do not allow a personal login on this VM, do
not copy it; ask for access for an agent account instead.

The login expires about once a day. Then the owner repeats it; running jobs continue.

## 3. Install

```bash
git clone https://github.com/alisachen-google/my-tpu-inference.git ~/my-tpu-inference
bash ~/my-tpu-inference/handoff/install_cdk.sh
```

It takes about half a minute. Repeat it until the last line is `CDK READY`. It never replaces anything that is already there; `--check` only checks. Then open
a new shell.

| It installs | Where |
|---|---|
| the `cdk` program (it updates itself later) | `~/bin/cdk` |
| the wrapper `cdkx`, which adds the codes cdk demands from agents | `~/bin/cdkx` |
| the internal `cloud-devkit-recipes` repository. Recipes import `cdk.common`, `cdk.agentx` and others from it | `~/cloud-devkit` |
| one access file per cluster: the two cdk clusters, and nap and gsc phx, which our scripts use outside cdk | `~/.config/cdk/kubeconfig` (default), `kubeconfig-cdkw8` (us-west8), `kubeconfig-nap`, `kubeconfig-gscphx` |
| the team's skills, if Claude Code is used on this machine | `~/.claude/skills/cdk` |
| `PATH`, `KUBECONFIG`, `CDK_ROOT_DIR`, `CDK_DATA_DIR` | `~/.bashrc` |

The two main steps by hand:

```bash
export CLOUDSDK_AUTH_ACCESS_TOKEN=$(gcloud auth application-default print-access-token)    # gcloud and git use the login of section 2
mkdir -p ~/bin ~/.config/cdk
gcloud storage cp gs://cloud-devkit/cdk-vm-bootstrap/bin/cdk ~/bin/cdk && chmod 755 ~/bin/cdk

URL=$(gcloud source-manager repos describe cloud-devkit-recipes --region us-central1 --project cloud-tpu-inference-test --format='value(uris.gitHttps)')
git clone -c credential."https://*.*.sourcemanager.dev".helper=gcloud.sh "$URL" ~/cloud-devkit
```

Older instructions also copy a `~/.cdk.ini` and a repository key. Neither is needed: cdk no longer reads the first, and the owner's login replaces the second.

To update the recipes later, set the same variable first, then `git -C ~/cloud-devkit pull`.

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
| `the login has expired or is not valid`, `invalid_rapt`, `invalid_grant`, `Failed to update cdk: ...`, or `cdkx: failed to parse ack codes` | the login has expired | the owner repeats section 2. Running jobs continue |
| `no login file at ...`, or `Request had insufficient authentication scopes` | there is no login file, so cdk used the VM's own account | section 2 |
| `this login cannot read ...` | the account has no access to the team's projects | use the right account, or ask for access |
| `MISSING git-credential-gcloud.sh` | gcloud's own `bin` folder is not on `PATH`; the file is in there | add that folder to `PATH` |
| the clone or a later pull asks for a user name, or says permission denied | `CLOUDSDK_AUTH_ACCESS_TOKEN` is not set, or it is older than an hour | set it again, as in section 3 |
| `The --agent-code ack code is missing or wrong` | `cdk` was called directly | call `cdkx` |
| `context "gke_..." does not exist` | the cluster file is missing, or `KUBECONFIG` and `CDK_CLUSTER` name different clusters | run the installer again; set both together |
| the wrong cluster answers | `CDK_PROFILE` was set, which this version ignores | use `CDK_CLUSTER` |

## 6. What was tested

On the old VM, in empty home folders, with only the login file: the whole installer, a second run, a missing and an invalid login file, both cdk clusters, the nap
and gsc phx access files, and rendering a job. Our Muse Spark job renders identically from the fresh checkout and from the old VM's.

Not tested: a different VM. Its network must reach Google's APIs and the cluster endpoints.

# SparkDeck product manual

SparkDeck is a local-first control plane for discovering, downloading, serving, comparing, and measuring models across one or more NVIDIA DGX Spark systems. The browser interface can be opened from any joined node, while one controller remains authoritative for cluster membership and management.

> [!NOTE]
> Every screenshot in this manual comes from SparkDeck's deterministic dummy-data environment. Names, temperatures, storage totals, model performance, and other values are illustrative and are not measured DGX Spark results.

For a first installation, start with the [two-node QuickStart](../QUICKSTART.md).

## Contents

- [Core cluster concepts](#core-cluster-concepts)
- [Dashboard](#dashboard)
- [Explore](#explore)
- [Models](#models)
- [Cluster](#cluster)
- [Switch](#switch)
- [Chat](#chat)
- [Compare](#compare)
- [Benchmarks](#benchmarks)
- [Usage](#usage)
- [Images](#images)
- [Storage](#storage)
- [Settings](#settings)
  - [Interface](#interface)
  - [DGX Spark cluster](#dgx-spark-cluster-settings)
  - [Hugging Face access](#hugging-face-access)
  - [RouterOS switch](#routeros-switch-settings)
  - [Community Features](#community-features)
  - [Support and legal](#support-and-legal)
  - [Software update](#software-update)
- [Logs](#logs)
- [Mobile navigation](#mobile-navigation)

## Core cluster concepts

- **Entry node:** the SparkDeck process whose URL is open in your browser.
- **Controller:** the one node that owns cluster membership and coordinates management work.
- **Joined node:** a worker that runs assigned work and forwards management requests to the controller.
- **Per-machine membership:** pairing one machine does not import other machines that it previously controlled. Join every physical machine separately.
- **Alternate entry, not failover:** an online worker URL opens the same controller-managed cluster, but workers do not automatically become controllers if the controller goes offline.
- **Controller transfer, not failover:** the controller role can be moved to a joined node on demand (for example before retiring or selling the controller machine) from Cluster Management or over MCP. The move is operator-driven: it requires every node online and on the latest build, brief management downtime, and it finishes by rejoining the old controller as an ordinary worker.
- **Node-targeted work:** downloads, image pulls, deployments, and model-weight transfers are assigned to explicit nodes.
- **Local-first data:** operational state, settings, credentials, prompts, responses, and detailed benchmark history stay on the systems you control. Community sharing is optional and separately disclosed.

### Automatic conversation routing

For replicated and grouped-sharded deployments, SparkDeck automatically prefers
the engine group that successfully handled an earlier matching conversation
prefix. OpenAI-compatible chat harnesses do not need to send a session ID.
New conversations use load balancing; shared system instructions, AGENTS.md,
and tool definitions alone do not establish affinity. Later turns must extend
a complete previously served prompt and contain assistant history. Tool and
leading-message changes invalidate the match rather than imply a cache hit.

Affinity stays sticky through normal active-stream fluctuations and yields when
the preferred group reaches its configured per-replica concurrency limit while
another healthy group has free slots, or when its active load reaches at least
four requests (or 50% of the least-loaded group's active count, whichever is
larger) above the least-loaded healthy group; normal failover remains in effect.
Hints contain hashes, expire after 30 minutes of inactivity, and reset
on controller restart or tracked deployment changes. They predict cache
locality, not guaranteed engine cache residency. Plain text completions and
requests without usable conversation history retain ordinary load balancing.

## Dashboard

The Dashboard is the cluster command center. It summarizes the current entry node and every paired node without combining per-machine telemetry into misleading cluster totals.

![Dashboard with illustrative four-node telemetry](screenshots/readme/sparkdeck-dashboard-dark.png)

Use it to:

- check CPU and GPU temperatures;
- inspect GPU utilization and unified-memory allocation;
- see online and offline cluster members;
- find active and queued inference requests;
- jump to running models, Chat, Cluster, or Benchmarks; and
- verify whether community benchmark synchronization is connected.

An offline node keeps its last known identity, but live telemetry is shown as unavailable. A running model can continue serving if the controller becomes unavailable, although cluster management is unavailable until the controller returns.

## Explore

Explore searches the Hugging Face catalog and helps decide what to download.

![Explore with illustrative community performance data](screenshots/readme/community-performance-dark.png)

The page provides:

- **Hugging Face** and **Community Run Models** views;
- model name, author, parameter count, estimated weight size, downloads, and likes;
- expandable rows for runtime compatibility and deployment actions;
- **Only what fits**, based on measured aggregate memory across cluster nodes when a sharded deployment can divide model weights among them, with per-node fit used when sharding is unavailable;
- **Only with community data**, available when Community Features are enabled; and
- fit colors: green for comfortable fit, orange for tight fit, and red when the weights do not fit.

When matching community data exists, SparkDeck displays an inference-speed estimate for the exact model name and context-window size together with the number of shared samples. It is phrased as sampled from other SparkDeck users and is an estimate, not a guarantee.

## Models

Models manages saved deployment configurations and active model servers for vLLM, llama.cpp `llama-server`, and SGLang.

![Models with illustrative saved and running deployments](screenshots/manual/models-dark.png)

Use it to:

- create an active deployment with **Add model**;
- pin, edit, and delete saved launch recipes;
- choose eligible nodes and deploy a saved recipe;
- start, stop, rename, or remove deployment records;
- connect an existing OpenAI-compatible endpoint;
- select the node or nodes that should run a deployment;
- require the correct number of eligible nodes for tensor parallelism; and
- inspect runtime, model identity, state, target nodes, configuration, and actions.

**Add model** creates a deployment record; it does not create a saved recipe. The current interface can delete saved recipes, but it does not create or duplicate them. Deleting a recipe does not remove existing deployments or cached model weights.

For a TP2 configuration, SparkDeck requires two selected nodes. Nodes without the necessary cached weights are disabled until the weights are downloaded or transferred there.

## Cluster

Cluster onboards machines over Tailscale and manages recognizable node names.

![Cluster Management with illustrative nodes](screenshots/readme/cluster-management-dark.png)

The page shows:

- the current node's identity and role;
- private access URLs and local port;
- online and offline members;
- editable names for any cluster node;
- removal for non-entry workers, including explicit offline recovery;
- a one-time pairing code; and
- the form used on a new machine to join an existing controller.

An online removal first tells the worker to revoke the old controller credential and become a standalone controller. **Forget node** is an offline recovery action: it removes only the controller's stale record, so the unreachable machine must later use **Leave cluster** or join again locally.

Pairing codes are temporary credentials. Do not place them in screenshots, support requests, chat messages, or committed files.

## Switch

Switch integrates supported MikroTik devices running RouterOS 7.x.

![RouterOS switch with illustrative health and interface data](screenshots/routeros-switch.png)

Depending on the switch model and RouterOS capabilities, SparkDeck can show:

- device identity, version, uptime, CPU load, and free memory;
- temperatures, voltage, power, and fan speed;
- supported fan target, full-speed, minimum-speed, and interval settings; and
- interface state, link downs, and receive/transmit traffic.

Automatic MNDP discovery works only on the local Layer-2 network. Routed networks and many Tailscale layouts require a manually entered private RouterOS HTTPS URL. SwOS is not supported because it does not expose the RouterOS REST API.

## Chat

Chat sends a conversation to one running deployment through SparkDeck's OpenAI-compatible proxy.

![Chat with an illustrative local conversation](screenshots/manual/chat-dark.png)

Use the deployment selector to choose a running model, enter a message, and inspect the response. SparkDeck records eligible timing and token measurements but does not store prompt or response content in benchmark telemetry.

Requests sent directly to a runtime's own port bypass SparkDeck, so they do not enter SparkDeck's queue, idle tracking, Usage counters, or benchmark history.

## Compare

Compare sends the same prompt to two running deployments and displays their results side by side.

![Compare with two illustrative model responses](screenshots/manual/compare-dark.png)

Use it for qualitative comparisons and observed latency checks. The two deployments can use different models, runtimes, quantizations, or settings. With managed local deployments, prompts and results stay on the systems you control. If either selection is a user-configured external OpenAI-compatible endpoint, SparkDeck sends that prompt to the external provider and receives the generated response from it; review that provider's privacy terms before use. SparkDeck benchmark records contain operational measurements, not the prompt or generated text.

## Benchmarks

Benchmarks organizes measurements captured through SparkDeck and, when enabled, privacy-preserving community estimates.

![Benchmarks with illustrative local and community evidence](screenshots/readme/benchmark-history-dark.png)

The page includes:

- coordinated runs grouped by model;
- prompt and generation throughput across context windows and C1, C2, C5, and C10 concurrency;
- tensor-parallel filters;
- local run history with runtime, quantization, speed, time to first token, and sync state;
- explicit community-sharing consent; and
- estimates matched by exact model name and context window.

![Benchmark detail charts using illustrative measurements](screenshots/benchmark-explorer-dark.png)

Community benchmark JSON includes the model identifier, context-window size, and measured inference tok/s. Coordinated runs also include request concurrency and, when recorded, tensor-parallel size. Prompts and outputs are never included. Turning sharing off stops future uploads and removes unsent uploads; it does not delete local benchmark history or recall already received data.

## Usage

Usage combines accounting from paired nodes without discarding each node's raw counters.

![Usage with illustrative token activity and model share](screenshots/manual/usage-dark.png)

It provides:

- lifetime token and request totals;
- peak-day, active-day, current-streak, and longest-streak summaries;
- a one-year daily activity heatmap with a color scale and per-day hover details;
- 7-day and 30-day trend charts;
- lifetime model or alias share; and
- sortable detailed accounting for input misses, cache hits, output, requests, average speed, and configured cost.

Aliases, merge groups, and routing rules change how rows are presented; they do not rewrite the underlying counters. Routing rules send one model's recorded totals to another model's row and can be set, changed, or removed per model from the **Edit usage model** dialog on this page. **Reset lifetime** is destructive and should be used only when the stored accounting is no longer needed.

## Images

Images inventories runtime container images across the cluster.

![Images with illustrative per-node availability](screenshots/manual/images-dark.png)

Use it to:

- pull a trusted registry image by explicit tag or digest;
- select exactly which nodes should download it;
- see image size, runtime compatibility, and per-node availability; and
- remove images that are not used by a deployment.

An image pull is not the same as a Hugging Face model download. Runtime images contain serving software; model weights are managed through Explore, Models, and Storage.

### Create a patched image

Choose **Create patched image**, select a base image or enter its registry reference,
and give the result a new explicit tag such as `sparkdeck/qwen-dflash:patch-v1`.
Select every node that will run the image. Upload a UTF-8 Python file or paste its
contents, and enter the absolute file destination inside the container. Add more
files if needed, then choose **Build patched image**. Limits are 16 files, 1 MiB
per file, and 4 MiB total.

SparkDeck adds or replaces these files without running the uploaded code during
the build. Only use code you trust: it executes when the runtime imports it.
The builder verifies each file's contents before publishing the new tag. All
selected nodes must resolve the same base image; differing cached versions fail
with an error instead of silently producing different runtime code. Existing
output tags are never overwritten. Use a new tag for each patch revision.

Build history shows per-node results, logs, and file hashes and survives page
refreshes. Uploaded source is not included in history; keep your original patch
files. If a build partly succeeds, inspect the node results before retrying with
a new tag. A SparkDeck restart interrupts build tracking and reports that state.

Once every selected node succeeds, enter the resulting tag in the deployment's
image field under Models and select those nodes. A baked-in patch does not need
a host runtime-file mount. Container mounts can still hide image files at their
mount destinations. Agents can use the same workflow through
`create_patched_image` and `list_image_patch_builds`.

## Storage

Storage is SparkDeck's opt-in Virtual NAS for complete Hugging Face cache entries.

![Storage inventory with illustrative cached weights](screenshots/readme/virtual-nas-inventory-dark.png)

Use it to:

- see model identity, revision, size, file count, and node availability;
- drag model weights from one node card to another on desktop;
- use the keyboard- and touch-friendly transfer form on any device;
- send one cached model to multiple online target nodes;
- monitor and cancel active transfer jobs, then manually re-queue a failed or cancelled transfer when needed; and
- delete one node's copy without affecting copies on other nodes.

![Storage transfer queue with illustrative progress](screenshots/readme/virtual-nas-transfer-dark.png)

Virtual NAS does not expose arbitrary directories or local cache paths. Deletion is refused while a model is serving or involved in an active transfer. Copies between independent node pairs run at the same time, while a copy that names a node already reading or receiving a model waits for that node to finish. Keep both nodes online and verify enough free space before copying large weights.

## Settings

Settings contains browser preferences, cluster-wide credentials and integrations, community access, legal information, and coordinated software updates.

![Settings with illustrative configuration state](screenshots/manual/settings-dark.png)

The **Save settings** button is enabled only after an editable value changes or a new Hugging Face token is entered.

### Interface

Choose **Follow system**, **Light**, or **Dark**. The selection is saved on the SparkDeck controller and becomes the loaded theme for browsers connected to that controller. The theme toggle at the bottom of the left navigation changes and persists the same controller setting.

### DGX Spark cluster settings

Open Cluster Management and review private-network guidance. Cluster membership itself is managed on the Cluster tab, not by editing hidden files.

### Hugging Face access

Save or clear the Hugging Face token used for gated and private repositories. The interface reports only whether a token is configured; it never returns the stored value to the browser.

### RouterOS switch settings

Open the Switch page to discover or configure a RouterOS device. RouterOS credentials stay on the selected SparkDeck node and are omitted from API responses.

### Community Features

Create an account, confirm the email address, sign in, reset a password, or sign out. A successful sign-in is shared with every joined node, including nodes disabled for model workloads, and each node's Settings page restores that paired account without requiring another browser-local sign-in. Account credentials remain in each node's private store and are not returned to the browser. Because sign-out applies across the joined cluster, SparkDeck asks for the paired account password again before it propagates that change. Community data becomes available only after the signed-in user also explicitly enables benchmark sharing on Benchmarks; signing in alone does not grant access.

### Support and legal

Open the Privacy Policy and Terms & Conditions or create a GitHub issue. The privacy disclosure distinguishes local SparkDeck data from information processed by optional hosted Community Features.

### Software update

Update the whole cluster to the immutable commit currently at `origin/main`. SparkDeck preflights all nodes, including a dry run of each Git tree transition, then updates workers one at a time and the controller last. Offline nodes, dirty tracked checkouts, local-file collisions, or unmanaged service layouts block the coordinated update before any node changes. Every clean node installs the verified target in detached-HEAD mode with ignored-file overwrite protection, preserving its branch pointer and non-conflicting local files while returning the service to the official main history. Nodes still running the older strict updater require one manual clean-checkout detach to `origin/main`; later updates handle divergence automatically. SparkDeck does not expose arbitrary branches, release selection, or downgrade controls.

## Logs

Logs shows deployment launches, shutdowns, crashes, and errors from the controller's SparkDeck service. Routine requests, debug messages, and warnings are omitted. Opening the UI through a joined worker still forwards this request to the controller; it does not show that worker's local service logs.

![Logs with illustrative application and runtime events](screenshots/manual/logs-dark.png)

Use the free-text search and event selector to narrow the list to deployment activity or errors. The list refreshes every five seconds; **Refresh** fetches the current entries immediately and **Export** downloads only the visible entries. Review an export before sharing it even though SparkDeck redacts recognized secrets.

Lifecycle monitoring continues while this page is closed. Events reflect observed deployment state changes, so very short transitions between checks can be missed. Recent events are held in memory and reset when the controller restarts. For full container output, open a deployment's own logs from Models.

## Mobile navigation

At mobile widths, the left navigation becomes a drawer opened from the top bar. Tables become stacked, touch-friendly rows; forms collapse to one column; and Storage provides a transfer form so drag-and-drop is never required. Press Escape, select a destination, or use the close control to dismiss the drawer.

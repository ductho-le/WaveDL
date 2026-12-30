const ICONS = {
  check: '<path d="M20 6 9 17l-5-5"/>',
  file: '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="m10 13-2 2 2 2"/><path d="m14 17 2-2-2-2"/>',
  open: '<path d="m6 14 1.5-2.9A2 2 0 0 1 9.24 10H20a2 2 0 0 1 1.94 2.5l-1.54 6a2 2 0 0 1-1.95 1.5H4a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h3.9a2 2 0 0 1 1.69.9l.81 1.2a2 2 0 0 0 1.67.9H18a2 2 0 0 1 2 2v2"/>',
  folder: '<path d="M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z"/>',
  save: '<path d="M15.2 3a2 2 0 0 1 1.4.6l3.8 3.8a2 2 0 0 1 .6 1.4V19a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2z"/><path d="M17 21v-7a1 1 0 0 0-1-1H8a1 1 0 0 0-1 1v7"/><path d="M7 3v4a1 1 0 0 0 1 1h7"/>',
  play: '<polygon points="6 3 20 12 6 21 6 3" fill="currentColor"/>',
  stop: '<rect x="5" y="5" width="14" height="14" rx="2" fill="currentColor"/>',
  reset: '<path d="M3 12a9 9 0 1 0 9-9 9.75 9.75 0 0 0-6.74 2.74L3 8"/><path d="M3 3v5h5"/>',
  copy: '<rect width="14" height="14" x="8" y="8" rx="2"/><path d="M4 16c-1.1 0-2-.9-2-2V4c0-1.1.9-2 2-2h10c1.1 0 2 .9 2 2"/>',
  terminal: '<polyline points="4 17 10 11 4 5"/><line x1="12" x2="20" y1="19" y2="19"/>',
  panel: '<rect width="18" height="18" x="3" y="3" rx="2"/><path d="M15 3v18"/><path d="m8 9 3 3-3 3"/>',
  left: '<path d="m12 19-7-7 7-7"/><path d="M19 12H5"/>',
  right: '<path d="m9 18 6-6-6-6"/>',
  up: '<path d="m18 15-6-6-6 6"/>',
  search: '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
  db: '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/><path d="M3 12A9 3 0 0 0 21 12"/>',
  layers: '<path d="m12.83 2.18a2 2 0 0 0-1.66 0L2.6 6.08a1 1 0 0 0 0 1.83l8.58 3.91a2 2 0 0 0 1.66 0l8.58-3.9a1 1 0 0 0 0-1.83Z"/><path d="m22 17.65-9.17 4.16a2 2 0 0 1-1.66 0L2 17.65"/><path d="m22 12.65-9.17 4.16a2 2 0 0 1-1.66 0L2 12.65"/>',
  wave: '<path d="M22 12h-2.48a2 2 0 0 0-1.93 1.46l-2.35 8.36a.25.25 0 0 1-.48 0L9.24 2.18a.25.25 0 0 0-.48 0l-2.35 8.36A2 2 0 0 1 4.49 12H2"/>',
  target: '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="6"/><circle cx="12" cy="12" r="2"/>',
  grid: '<rect width="18" height="18" x="3" y="3" rx="2"/><path d="M3 9h18"/><path d="M3 15h18"/><path d="M9 3v18"/><path d="M15 3v18"/>',
  star: '<path fill="currentColor" stroke="none" d="M11.525 2.295a.53.53 0 0 1 .95 0l2.31 4.679a2.123 2.123 0 0 0 1.595 1.16l5.166.756a.53.53 0 0 1 .294.904l-3.736 3.638a2.123 2.123 0 0 0-.611 1.878l.882 5.14a.53.53 0 0 1-.771.56l-4.618-2.428a2.122 2.122 0 0 0-1.973 0L6.396 21.01a.53.53 0 0 1-.77-.56l.881-5.139a2.122 2.122 0 0 0-.611-1.879L2.16 9.795a.53.53 0 0 1 .294-.906l5.165-.755a2.122 2.122 0 0 0 1.597-1.16z"/>',
  zap: '<path d="M4 14a1 1 0 0 1-.78-1.63l9.9-10.2a.5.5 0 0 1 .86.46l-1.92 6.02A1 1 0 0 0 13 10h7a1 1 0 0 1 .78 1.63l-9.9 10.2a.5.5 0 0 1-.86-.46l1.92-6.02A1 1 0 0 0 11 14z"/>',
  split: '<rect width="7" height="18" x="3" y="3" rx="1"/><rect width="7" height="7" x="14" y="3" rx="1"/><rect width="7" height="7" x="14" y="14" rx="1"/>',
  scale: '<path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/><path d="M7 21h10"/><path d="M12 3v18"/><path d="M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2"/>',
  chart: '<path d="M3 3v16a2 2 0 0 0 2 2h16"/><path d="m19 9-5 5-4-4-3 3"/>',
  package: '<path d="m7.5 4.27 9 5.15"/><path d="M21 8a2 2 0 0 0-1-1.73l-7-4a2 2 0 0 0-2 0l-7 4A2 2 0 0 0 3 8v8a2 2 0 0 0 1 1.73l7 4a2 2 0 0 0 2 0l7-4A2 2 0 0 0 21 16Z"/><path d="m3.3 7 8.7 5 8.7-5"/><path d="M12 22V12"/>',
  sparkle: '<path d="M9.937 15.5A2 2 0 0 0 8.5 14.063l-6.135-1.582a.5.5 0 0 1 0-.962L8.5 9.936A2 2 0 0 0 9.937 8.5l1.582-6.135a.5.5 0 0 1 .963 0L14.063 8.5A2 2 0 0 0 15.5 9.937l6.135 1.581a.5.5 0 0 1 0 .964L15.5 14.063a2 2 0 0 0-1.437 1.437l-1.582 6.135a.5.5 0 0 1-.963 0z"/>',
  alert: '<circle cx="12" cy="12" r="10"/><line x1="12" x2="12" y1="8" y2="12"/><line x1="12" x2="12.01" y1="16" y2="16"/>',
  close: '<path d="m6 6 12 12M6 18 18 6"/>',
  home: '<path d="m3 10 9-7 9 7v10a1 1 0 0 1-1 1h-5v-7H9v7H4a1 1 0 0 1-1-1Z"/>',
};

function icon(name, className = "") {
  return `<svg class="icon ${className}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICONS[name] || ""}</svg>`;
}

const MODEL_CATALOG = [
  { name: "cnn", cat: "Classic CNN", dims: ["1D", "2D", "3D"], note: "Fast universal baseline" },
  { name: "resnet18", cat: "Classic CNN", dims: ["1D", "2D", "3D"], note: "Residual network (18 layers)" },
  { name: "resnet34", cat: "Classic CNN", dims: ["1D", "2D", "3D"], note: "Residual network (34 layers)" },
  { name: "resnet50", cat: "Classic CNN", dims: ["1D", "2D", "3D"], note: "Bottleneck ResNet (50 layers)" },
  { name: "resnet18_pretrained", cat: "Classic CNN", dims: ["2D"], pretrained: true, note: "ImageNet pretrained ResNet-18" },
  { name: "resnet50_pretrained", cat: "Classic CNN", dims: ["2D"], pretrained: true, note: "ImageNet pretrained ResNet-50" },
  { name: "densenet121", cat: "Classic CNN", dims: ["1D", "2D", "3D"], note: "Dense feature reuse (121L)" },
  { name: "densenet169", cat: "Classic CNN", dims: ["1D", "2D", "3D"], note: "Dense feature reuse (169L)" },
  { name: "densenet121_pretrained", cat: "Classic CNN", dims: ["2D"], pretrained: true, note: "ImageNet DenseNet-121" },
  { name: "mobilenet_v3_small", cat: "Efficient CNN", dims: ["2D"], pretrained: true, note: "Ultra-fast lightweight 2D" },
  { name: "mobilenet_v3_large", cat: "Efficient CNN", dims: ["2D"], pretrained: true, note: "MobileNetV3 high capacity" },
  { name: "efficientnet_b0", cat: "Efficient CNN", dims: ["2D"], pretrained: true, note: "Compound-scaled CNN (B0)" },
  { name: "efficientnet_b2", cat: "Efficient CNN", dims: ["2D"], pretrained: true, note: "Compound-scaled CNN (B2)" },
  { name: "efficientnet_b4", cat: "Efficient CNN", dims: ["2D"], pretrained: true, note: "Compound-scaled CNN (B4)" },
  { name: "efficientnet_b7", cat: "Efficient CNN", dims: ["2D"], pretrained: true, note: "Compound-scaled CNN (B7)" },
  { name: "efficientnet_v2_s", cat: "Efficient CNN", dims: ["2D"], pretrained: true, note: "Fast progressive training (S)" },
  { name: "efficientnet_v2_m", cat: "Efficient CNN", dims: ["2D"], pretrained: true, note: "EfficientNetV2 Medium" },
  { name: "efficientnet_v2_l", cat: "Efficient CNN", dims: ["2D"], pretrained: true, note: "EfficientNetV2 Large" },
  { name: "regnet_y_400mf", cat: "Efficient CNN", dims: ["2D"], pretrained: true, note: "RegNetY 400M FLOPs" },
  { name: "regnet_y_800mf", cat: "Efficient CNN", dims: ["2D"], pretrained: true, note: "RegNetY 800M FLOPs" },
  { name: "regnet_y_1_6gf", cat: "Efficient CNN", dims: ["2D"], pretrained: true, note: "RegNetY 1.6G FLOPs" },
  { name: "regnet_y_3_2gf", cat: "Efficient CNN", dims: ["2D"], pretrained: true, note: "RegNetY 3.2G FLOPs" },
  { name: "regnet_y_8gf", cat: "Efficient CNN", dims: ["2D"], pretrained: true, note: "RegNetY 8.0G FLOPs" },
  { name: "convnext_tiny", cat: "Modern CNN", dims: ["1D", "2D", "3D"], note: "7x7 depthwise modern CNN" },
  { name: "convnext_small", cat: "Modern CNN", dims: ["1D", "2D", "3D"], note: "ConvNeXt Small" },
  { name: "convnext_base", cat: "Modern CNN", dims: ["1D", "2D", "3D"], note: "ConvNeXt Base" },
  { name: "convnext_tiny_pretrained", cat: "Modern CNN", dims: ["2D"], pretrained: true, note: "ImageNet ConvNeXt-Tiny" },
  { name: "convnext_v2_tiny", cat: "Modern CNN", dims: ["1D", "2D", "3D"], note: "GRN-enhanced ConvNeXt V2" },
  { name: "convnext_v2_small", cat: "Modern CNN", dims: ["1D", "2D", "3D"], note: "ConvNeXt V2 Small" },
  { name: "convnext_v2_base", cat: "Modern CNN", dims: ["1D", "2D", "3D"], note: "ConvNeXt V2 Base" },
  { name: "convnext_v2_tiny_pretrained", cat: "Modern CNN", dims: ["2D"], pretrained: true, note: "ImageNet ConvNeXt-V2" },
  { name: "unireplknet_tiny", cat: "Modern CNN", dims: ["1D", "2D", "3D"], note: "Large-kernel re-param CNN" },
  { name: "unireplknet_small", cat: "Modern CNN", dims: ["1D", "2D", "3D"], note: "UniRepLKNet Small" },
  { name: "unireplknet_base", cat: "Modern CNN", dims: ["1D", "2D", "3D"], note: "UniRepLKNet Base" },
  { name: "vit_tiny", cat: "Transformer", dims: ["1D", "2D"], note: "Patch Vision Transformer" },
  { name: "vit_small", cat: "Transformer", dims: ["1D", "2D"], note: "ViT Small" },
  { name: "vit_base", cat: "Transformer", dims: ["1D", "2D"], note: "ViT Base" },
  { name: "swin_t", cat: "Transformer", dims: ["2D"], pretrained: true, note: "Shifted-window Transformer" },
  { name: "swin_s", cat: "Transformer", dims: ["2D"], pretrained: true, note: "Swin Small" },
  { name: "swin_b", cat: "Transformer", dims: ["2D"], pretrained: true, note: "Swin Base" },
  { name: "maxvit_tiny", cat: "Transformer", dims: ["2D"], pretrained: true, note: "Multi-axis attention (Tiny)" },
  { name: "maxvit_small", cat: "Transformer", dims: ["2D"], pretrained: true, note: "MaxViT Small" },
  { name: "maxvit_base", cat: "Transformer", dims: ["2D"], pretrained: true, note: "MaxViT Base" },
  { name: "fastvit_t8", cat: "Hybrid", dims: ["2D"], pretrained: true, note: "Reparam hybrid ViT (T8)" },
  { name: "fastvit_t12", cat: "Hybrid", dims: ["2D"], pretrained: true, note: "FastViT T12" },
  { name: "fastvit_s12", cat: "Hybrid", dims: ["2D"], pretrained: true, note: "FastViT S12" },
  { name: "fastvit_sa12", cat: "Hybrid", dims: ["2D"], pretrained: true, note: "FastViT SA12" },
  { name: "caformer_s18", cat: "Hybrid", dims: ["2D"], pretrained: true, note: "Conv + Attention MetaFormer" },
  { name: "caformer_s36", cat: "Hybrid", dims: ["2D"], pretrained: true, note: "CAFormer S36" },
  { name: "caformer_m36", cat: "Hybrid", dims: ["2D"], pretrained: true, note: "CAFormer M36" },
  { name: "poolformer_s12", cat: "Hybrid", dims: ["2D"], pretrained: true, note: "Pooling MetaFormer S12" },
  { name: "efficientvit_m1", cat: "Hybrid", dims: ["2D"], pretrained: true, note: "Cascaded group attention" },
  { name: "efficientvit_b1", cat: "Hybrid", dims: ["2D"], pretrained: true, note: "EfficientViT B1" },
  { name: "efficientvit_b2", cat: "Hybrid", dims: ["2D"], pretrained: true, note: "EfficientViT B2" },
  { name: "efficientvit_l2", cat: "Hybrid", dims: ["2D"], pretrained: true, note: "EfficientViT L2" },
  { name: "mamba_1d", cat: "SSM / Mamba", dims: ["1D"], note: "Selective State Space (1D)" },
  { name: "vim_tiny", cat: "SSM / Mamba", dims: ["2D"], note: "Bidirectional Vision Mamba" },
  { name: "vim_small", cat: "SSM / Mamba", dims: ["2D"], note: "Vision Mamba Small" },
  { name: "vim_base", cat: "SSM / Mamba", dims: ["2D"], note: "Vision Mamba Base" },
  { name: "s4d_small", cat: "SSM / Mamba", dims: ["1D"], note: "Diagonal State Space (1D)" },
  { name: "s4d", cat: "SSM / Mamba", dims: ["1D"], note: "S4D Standard (long 1D)" },
  { name: "s4d_large", cat: "SSM / Mamba", dims: ["1D"], note: "S4D Large" },
  { name: "tcn_small", cat: "Specialized", dims: ["1D"], note: "Dilated causal TCN (Small)" },
  { name: "tcn", cat: "Specialized", dims: ["1D"], note: "Temporal ConvNet for 1D waves" },
  { name: "tcn_large", cat: "Specialized", dims: ["1D"], note: "Temporal ConvNet (Large)" },
  { name: "wavenet_small", cat: "Specialized", dims: ["1D"], note: "Gated dilated WaveNet (Small)" },
  { name: "wavenet", cat: "Specialized", dims: ["1D"], note: "WaveNet for ultrasonic/audio" },
  { name: "wavenet_large", cat: "Specialized", dims: ["1D"], note: "WaveNet (Large)" },
  { name: "resnet3d_18", cat: "Specialized", dims: ["3D"], pretrained: true, note: "3D volumetric ResNet-18" },
  { name: "mc3_18", cat: "Specialized", dims: ["3D"], pretrained: true, note: "Mixed 3D/2D spatio-temporal" },
  { name: "unet_regression", cat: "Specialized", dims: ["1D", "2D", "3D"], note: "U-Net encoder-decoder → Vector" },
  { name: "unet_field", cat: "Specialized", dims: ["2D", "field"], note: "Dense 2D field map (N,H,W)" },
  { name: "inversionnet", cat: "Specialized", dims: ["2D", "field"], note: "Skip-free 2D encoder-decoder (Deconv)" },
  { name: "inversionnet_resize", cat: "Specialized", dims: ["2D", "field"], note: "Skip-free 2D encoder-decoder (Resize-Conv)" }
];

const DEFAULTS = {
  model: "cnn",
  pretrained: false,
  import_modules: [],
  batch_size: 128,
  lr: 0.001,
  epochs: 1000,
  patience: 20,
  weight_decay: 0.0001,
  grad_clip: 1.0,
  grad_accum_steps: 1,
  loss: "mse",
  selection_metric: "loss",
  huber_delta: 1.0,
  loss_weights: "",
  optimizer: "adamw",
  momentum: 0.9,
  nesterov: false,
  betas: "0.9,0.999",
  scheduler: "plateau",
  scheduler_factor: 0.5,
  scheduler_patience: 10,
  min_lr: 0.000001,
  warmup_epochs: 5,
  step_size: 30,
  milestones: "",
  cv: 0,
  cv_stratify: false,
  cv_bins: 10,
  data_path: "",
  val_data_path: "",
  output_dir: "./experiments",
  cache_dir: "",
  resume: "",
  save_every: 50,
  fresh: false,
  workers: -1,
  seed: 2025,
  deterministic: false,
  cache_validate: "sha256",
  single_channel: false,
  input_channels: "",
  input_transform: "none",
  input_range: "",
  target_scaling: "standard",
  target_range: "",
  allow_pickle: false,
  precision: "bf16",
  compile: false,
  no_tf32: false,
  wandb: false,
  wandb_watch: false,
  project_name: "DL-Training",
  run_name: "",
  constraint: [],
  constraint_file: "",
  constraint_weight: [0.1],
  constraint_reduction: "mse"
};

let state = JSON.parse(JSON.stringify(DEFAULTS));
let extraConfigKeys = {};
let activeModelCat = "All";
let activeDimFilter = "all";
let dataFileCheck = { checked: false, exists: false, is_file: false, size_mb: null };
let pollTimer = null;
let statusPollInFlight = false;
let pollGeneration = 0;
let logOffset = 0;
let activeJobId = null;
let wasJobRunning = false;
let yamlManuallyEdited = false;
let tCheckpointManual = false;
let tImportManual = false;
let tPickleManual = false;
let remoteSessionToken = "";

function isRemoteAuthMode() {
  const meta = document.querySelector('meta[name="wavedl-token"]');
  return Boolean(meta && !meta.content);
}

function getSessionToken() {
  const meta = document.querySelector('meta[name="wavedl-token"]');
  if (meta && meta.content) return meta.content;
  if (remoteSessionToken) return remoteSessionToken;
  try {
    const stored = sessionStorage.getItem("wavedl-token");
    if (stored) {
      remoteSessionToken = stored;
      return stored;
    }
  } catch (_) {}
  return "";
}

function openTokenModal(errMsg = "") {
  const modal = document.getElementById("tokenModal");
  const errEl = document.getElementById("tokenError");
  const input = document.getElementById("remoteTokenInput");
  if (!modal) return;
  if (errEl) errEl.textContent = errMsg;
  modal.classList.add("open");
  if (input) {
    input.value = "";
    setTimeout(() => input.focus(), 0);
  }
}

function closeTokenModal() {
  const modal = document.getElementById("tokenModal");
  if (modal) modal.classList.remove("open");
}

function handleAuthFailure(res) {
  if (res && res.status === 403 && isRemoteAuthMode()) {
    remoteSessionToken = "";
    try {
      sessionStorage.removeItem("wavedl-token");
    } catch (_) {}
    openTokenModal("Session token invalid or expired. Enter the token printed by wavedl-gui.");
    return true;
  }
  return false;
}

async function submitRemoteToken() {
  const input = document.getElementById("remoteTokenInput");
  const errEl = document.getElementById("tokenError");
  const btn = document.getElementById("tokenSubmitBtn");
  const candidate = (input ? input.value : "").trim();
  if (!candidate) {
    if (errEl) errEl.textContent = "Please paste the session token from the server terminal.";
    return;
  }
  if (btn) btn.disabled = true;
  if (errEl) errEl.textContent = "";
  try {
    const res = await fetch("/api/info", {
      headers: { "X-WaveDL-Token": candidate }
    });
    if (!res.ok) {
      if (errEl) errEl.textContent = "Invalid session token. Check the terminal output of wavedl-gui.";
      return;
    }
    remoteSessionToken = candidate;
    try {
      sessionStorage.setItem("wavedl-token", candidate);
    } catch (_) {}
    closeTokenModal();
    showToast("Authenticated with remote session token");
    loadConfigFromFile(true);
    syncModelsFromServer();
    checkTrainingStatus();
  } catch (e) {
    if (errEl) errEl.textContent = `Authentication check failed: ${e}`;
  } finally {
    if (btn) btn.disabled = false;
  }
}

function authHeaders(extra = {}) {
  const headers = Object.assign({}, extra);
  const token = getSessionToken();
  if (token) {
    headers["X-WaveDL-Token"] = token;
  }
  return headers;
}

function updateThemeButton() {
  const theme = document.documentElement.dataset.theme || "auto";
  const labels = { auto: "Auto", light: "Light", dark: "Dark" };
  const next = { auto: "light", light: "dark", dark: "auto" }[theme];
  const icons = {
    auto: '<rect x="3" y="4" width="18" height="12" rx="2"/><path d="M8 20h8M12 16v4"/>',
    light: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M2 12h2M20 12h2M4.93 4.93l1.42 1.42M17.65 17.65l1.42 1.42M4.93 19.07l1.42-1.42M17.65 6.35l1.42-1.42"/>',
    dark: '<path d="M20.9 13A9 9 0 0 1 11 3.1 9 9 0 1 0 20.9 13Z"/>'
  };
  const button = document.getElementById("themeToggle");
  const label = `Theme: ${labels[theme]}. Switch to ${labels[next]}`;
  button.title = label;
  button.setAttribute("aria-label", label);
  button.innerHTML = `<svg aria-hidden="true" class="icon" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" viewBox="0 0 24 24">${icons[theme]}</svg>`;
}

function cycleTheme() {
  const theme = document.documentElement.dataset.theme || "auto";
  const next = { auto: "light", light: "dark", dark: "auto" }[theme];
  if (next === "auto") delete document.documentElement.dataset.theme;
  else document.documentElement.dataset.theme = next;
  try {
    localStorage.setItem("wavedl-theme", next);
  } catch (_) {}
  updateThemeButton();
}

function postHeaders() {
  return authHeaders({ "Content-Type": "application/json" });
}

function updateModelCountLabels() {
  const count = MODEL_CATALOG.length;
  const desc = document.getElementById("modelCountDesc");
  if (desc) desc.textContent = String(count);
  const pill = document.getElementById("allModelsCountPill");
  if (pill) pill.textContent = `All Models (${count})`;
}

async function syncModelsFromServer() {
  try {
    const res = await fetch("/api/models", { headers: authHeaders() });
    if (!res.ok) {
      handleAuthFailure(res);
      return;
    }
    const data = await res.json();
    if (!Array.isArray(data.models) || data.models.length === 0) return;
    const existing = new Set(MODEL_CATALOG.map(m => m.name));
    let added = false;
    for (const item of data.models) {
      if (item && item.name && !existing.has(item.name)) {
        MODEL_CATALOG.push({
          name: item.name,
          cat: "Registered",
          dims: Array.isArray(item.dims) ? item.dims : [],
          note: item.supports_spatial_output ? "Registered dense 2D model" : "Registered model"
        });
        existing.add(item.name);
        added = true;
      }
    }
    if (added) {
      renderModelCategoryPills();
      updateModelCountLabels();
      renderModelGrid();
    }
  } catch (_) {}
}

function renderModelCategoryPills() {
  const cats = ["All", ...new Set(MODEL_CATALOG.map(m => m.cat))];
  const container = document.getElementById("modelCatPills");
  container.textContent = "";
  cats.forEach(c => {
    const pill = document.createElement("button");
    pill.type = "button";
    pill.className = `pill${c === activeModelCat ? " active" : ""}`;
    pill.textContent = c === "All" ? "All families" : c;
    pill.addEventListener("click", () => setModelCat(c));
    container.appendChild(pill);
  });
}

function init() {
  updateThemeButton();
  document.getElementById("stepperNav").addEventListener("keydown", e => {
    if (e.key !== "ArrowLeft" && e.key !== "ArrowRight") return;
    const buttons = [...document.querySelectorAll("#stepperNav .step-btn")];
    const index = buttons.indexOf(document.activeElement);
    if (index === -1) return;
    e.preventDefault();
    const next = Math.max(0, Math.min(buttons.length - 1, index + (e.key === "ArrowRight" ? 1 : -1)));
    goToStep(next + 1);
    buttons[next].focus();
  });
  renderModelCategoryPills();
  updateModelCountLabels();

  if (window.innerWidth <= 760) toggleConfigPane(false);
  goToStep(1);
  applyStateToDOM();
  if (isRemoteAuthMode() && !getSessionToken()) {
    openTokenModal();
  } else {
    loadConfigFromFile(true);
    syncModelsFromServer();
    checkTrainingStatus();
  }
}

function syncStep5DerivedDefaults() {
  const ckpt = document.getElementById("t_checkpoint");
  if (!tCheckpointManual) {
    ckpt.value = `${(state.output_dir || ".").replace(/[\\/]+$/, "")}/best_checkpoint`;
  }
  const tImp = document.getElementById("t_import_modules");
  if (!tImportManual) {
    tImp.value = Array.isArray(state.import_modules) ? state.import_modules.join(", ") : "";
  }
  const tPickle = document.getElementById("t_allow_pickle");
  if (!tPickleManual) {
    tPickle.checked = Boolean(state.allow_pickle);
  }
  updateTestSummary();
}

function updateTestSummary() {
  const parts = [];
  const ic = (document.getElementById("t_input_channels").value || "").trim();
  const bs = (document.getElementById("t_batch_size").value || "").trim();
  const opset = (document.getElementById("t_export_opset").value || "").trim();
  const fmt = (document.getElementById("t_plot_format").value || "").trim();
  if (ic) parts.push(`ch=${ic}`);
  if (bs) parts.push(`bs=${bs}`);
  if (opset) parts.push(`opset=${opset}`);
  if (fmt) parts.push(fmt);
  if (document.getElementById("t_no_tf32").checked) parts.push("no_tf32");
  if (document.getElementById("t_no_denorm").checked) parts.push("no_denorm");
  if (document.getElementById("t_allow_pickle").checked) parts.push("allow_pickle");
  if ((document.getElementById("t_import_modules").value || "").trim()) parts.push("custom_import");
  const el = document.getElementById("advTestSummary");
  if (el) el.textContent = parts.length ? parts.join(" · ") : "Auto from checkpoint";
}

function goToStep(stepNum) {
  if (stepNum === 5) {
    syncStep5DerivedDefaults();
  }
  for (let i = 1; i <= 5; i++) {
    document.getElementById(`panel-step-${i}`).classList.toggle("active", i === stepNum);
  }
  document.querySelectorAll("#stepperNav .step-btn").forEach((b, idx) => {
    b.classList.toggle("active", idx + 1 === stepNum);
    if (idx + 1 === stepNum) b.setAttribute("aria-current", "step");
    else b.removeAttribute("aria-current");
  });
  document.querySelector(".wizard-pane").scrollTop = 0;
  if (window.matchMedia("(max-width: 1100px)").matches) window.scrollTo(0, 0);
}

function setConsoleDrawer(open) {
  document.getElementById("consoleDrawer").classList.toggle("open", open);
  document.getElementById("consoleToggle").setAttribute("aria-expanded", String(open));
}

function toggleConsoleDrawer() {
  setConsoleDrawer(!document.getElementById("consoleDrawer").classList.contains("open"));
}

function toggleConfigPane(moveFocus = true) {
  const pane = document.querySelector(".right-pane");
  const hidden = pane.classList.toggle("hidden");
  const showBtn = document.getElementById("showConfigBtn");
  showBtn.hidden = !hidden;
  if (!moveFocus) return;
  if (hidden) {
    showBtn.focus();
  } else {
    document.getElementById("configFilePath").focus({ preventScroll: true });
    if (window.matchMedia("(max-width: 1100px)").matches) pane.scrollIntoView();
  }
}

function useSuggestedCheckpoint() {
  tCheckpointManual = false;
  syncStep5DerivedDefaults();
}

function clearStaleModelKwargs(prevModel, nextModel) {
  if (
    prevModel !== nextModel &&
    Object.prototype.hasOwnProperty.call(extraConfigKeys, "model_kwargs")
  ) {
    delete extraConfigKeys.model_kwargs;
    showToast("Cleared previous model_kwargs after switching model");
  }
}

function applyPreset(name) {
  const prevModel = state.model;
  let presetMsg = "";
  if (name === "baseline") {
    Object.assign(state, {
      model: "cnn", pretrained: false, batch_size: 128, lr: 0.001,
      optimizer: "adamw", scheduler: "plateau", loss: "mse", precision: "bf16", compile: false, cv: 0
    });
    presetMsg = "Template applied: Standard Baseline (CNN)";
  } else if (name === "convnext") {
    Object.assign(state, {
      model: "convnext_v2_tiny", pretrained: false, batch_size: 64, lr: 0.0005,
      optimizer: "adamw", scheduler: "cosine", loss: "mse", precision: "bf16", compile: true, cv: 0
    });
    presetMsg = "Template applied: ConvNeXt V2 + Cosine";
  } else if (name === "waveform1d") {
    Object.assign(state, {
      model: "tcn", pretrained: false, batch_size: 128, lr: 0.003,
      optimizer: "adamw", scheduler: "onecycle", loss: "mse", precision: "bf16", cv: 0
    });
    presetMsg = "Template applied: 1D Waveform (TCN)";
  } else if (name === "field2d") {
    Object.assign(state, {
      model: "unet_field", pretrained: false, batch_size: 32, lr: 0.001,
      optimizer: "adamw", scheduler: "cosine", loss: "mse", precision: "bf16", cv: 0
    });
    presetMsg = "Template applied: 2D Property Map (U-Net Field)";
  }
  const clearedKwargs =
    prevModel !== state.model &&
    Object.prototype.hasOwnProperty.call(extraConfigKeys, "model_kwargs");
  if (clearedKwargs) {
    delete extraConfigKeys.model_kwargs;
  }
  applyStateToDOM();
  if (presetMsg) {
    showToast(clearedKwargs ? `${presetMsg} (cleared previous model_kwargs)` : presetMsg);
  }
}

function setDimFilter(dim) {
  activeDimFilter = dim;
  document.querySelectorAll("#dimFilterPills .pill").forEach(p => {
    p.classList.toggle("active", p.getAttribute("data-dim") === dim);
  });
  renderModelGrid();
}

function setModelCat(cat) {
  activeModelCat = cat;
  document.querySelectorAll("#modelCatPills .pill").forEach(p => {
    p.classList.toggle("active", p.textContent === (cat === "All" ? "All families" : cat));
  });
  renderModelGrid();
}

function renderModelGrid() {
  const q = (document.getElementById("modelSearch").value || "").toLowerCase().trim();
  const grid = document.getElementById("modelGrid");
  const filtered = MODEL_CATALOG.filter(m => {
    const matchCat = activeModelCat === "All" || m.cat === activeModelCat;
    const matchDim = activeDimFilter === "all" || m.dims.includes(activeDimFilter);
    const matchQ = !q || m.name.toLowerCase().includes(q) || m.cat.toLowerCase().includes(q) || m.note.toLowerCase().includes(q);
    return matchCat && matchDim && matchQ;
  });
  grid.textContent = "";
  if (filtered.length === 0) {
    const empty = document.createElement("div");
    empty.className = "model-empty";
    empty.textContent = `No models match this filter. Click "All Models (${MODEL_CATALOG.length})" above.`;
    grid.appendChild(empty);
    return;
  }

  const makeSpan = (className, text) => {
    const span = document.createElement("span");
    span.className = className;
    if (text !== undefined) span.textContent = text;
    return span;
  };
  filtered.forEach(m => {
    const selected = state.model === m.name;
    const card = document.createElement("button");
    card.type = "button";
    card.className = `model-card${selected ? " active" : ""}`;
    card.title = m.name;
    card.setAttribute("aria-pressed", String(selected));
    card.addEventListener("click", () => chooseModel(m.name));

    const top = makeSpan("model-card-top");
    top.appendChild(makeSpan("model-id", m.name));
    if (m.pretrained) top.insertAdjacentHTML("beforeend", icon("star", "model-star"));
    card.appendChild(top);
    if (selected) {
      const check = makeSpan("model-check");
      check.innerHTML = icon("check");
      card.appendChild(check);
    }
    card.appendChild(makeSpan("model-meta", m.note));

    const bottom = makeSpan("model-card-bottom");
    m.dims.forEach(d => bottom.appendChild(makeSpan("dim-badge", d)));
    bottom.appendChild(makeSpan("model-family", m.cat));
    card.appendChild(bottom);
    grid.appendChild(card);
  });
}

function modelSupportsPretrained(name) {
  const meta = MODEL_CATALOG.find(m => m.name === name);
  if (!meta) return null;
  if (meta.cat === "Registered" && meta.pretrained === undefined) return null;
  return Boolean(meta.pretrained);
}

function clearUnsupportedPretrained(name) {
  if (modelSupportsPretrained(name) === false) {
    state.pretrained = false;
    const el = document.getElementById("f_pretrained");
    if (el) el.checked = false;
  }
}

function chooseModel(name) {
  const prevModel = state.model;
  state.model = name;
  document.getElementById("f_model").value = name;
  if (name.endsWith("_pretrained")) {
    state.pretrained = true;
    document.getElementById("f_pretrained").checked = true;
  } else {
    clearUnsupportedPretrained(name);
  }
  clearStaleModelKwargs(prevModel, name);
  renderModelGrid();
  syncFromForm();
}

function onModelInput() {
  const prevModel = state.model;
  state.model = document.getElementById("f_model").value.trim() || "cnn";
  clearUnsupportedPretrained(state.model);
  clearStaleModelKwargs(prevModel, state.model);
  renderModelGrid();
  syncFromForm();
}

let pathCheckTimer = null;
let pathCheckGeneration = 0;
function onDataPathChange() {
  clearTimeout(pathCheckTimer);
  const generation = ++pathCheckGeneration;
  dataFileCheck = { checked: false, exists: false, is_file: false, size_mb: null };
  syncFromForm();
  if (state.data_path) {
    const path = state.data_path;
    pathCheckTimer = setTimeout(() => verifyDataPath(path, generation), 220);
  }
}

function onOutputDirChange() {
  syncFromForm();
  if (!tCheckpointManual) {
    const ckpt = document.getElementById("t_checkpoint");
    if (ckpt) {
      ckpt.value = `${(state.output_dir || ".").replace(/[\\/]+$/, "")}/best_checkpoint`;
    }
  }
}

async function verifyDataPath(pathStr, generation) {
  let result = { checked: true, exists: false, is_file: false, size_mb: null };
  try {
    const res = await fetch(`/api/check_path?path=${encodeURIComponent(pathStr)}`, {
      headers: authHeaders()
    });
    if (!res.ok) {
      if (handleAuthFailure(res)) return;
    } else {
      result = { ...result, ...await res.json() };
    }
  } catch (_) {}
  if (generation !== pathCheckGeneration || state.data_path !== pathStr) return;
  dataFileCheck = result;
  updateSummaryAndBadges();
}

function selectPill(field, val) {
  const prev = state[field];
  state[field] = val;
  if (field === "scheduler") {
    const sfEl = document.getElementById("f_scheduler_factor");
    if (val === "exponential" && state.scheduler_factor === 0.5) {
      state.scheduler_factor = 0.95;
      if (sfEl) sfEl.value = 0.95;
    } else if (prev === "exponential" && val !== "exponential" && state.scheduler_factor === 0.95) {
      state.scheduler_factor = 0.5;
      if (sfEl) sfEl.value = 0.5;
    }
  }
  const container = document.getElementById(`pills_${field}`);
  if (container) {
    container.querySelectorAll(".pill").forEach(p => {
      p.classList.toggle("active", p.getAttribute("data-val") === val);
    });
  }
  updateConditionalFields();
  syncFromForm();
}

function setVal(id, val) {
  const el = document.getElementById(id);
  if (el) {
    el.value = val;
    syncFromForm();
  }
}





function onToggleCV(enabled) {
  state.cv = enabled ? Math.max(2, state.cv || 5) : 0;
  document.getElementById("toggle_cv_enabled").checked = enabled;
  document.getElementById("f_cv").value = state.cv;
  updateConditionalFields();
  syncFromForm();
}

function onCvBlur() {
  if (!document.getElementById("toggle_cv_enabled").checked) return;
  const input = document.getElementById("f_cv");
  const rawCv = parseInt(input.value, 10);
  const clamped = Number.isFinite(rawCv) ? Math.max(2, Math.min(100, rawCv)) : 5;
  input.value = clamped;
  state.cv = clamped;
  syncFromForm();
}

function onToggleConstraints(enabled) {
  document.getElementById("constraintsDetailsBox").style.display = enabled ? "" : "none";
  if (!enabled) {
    document.getElementById("f_constraint").value = "";
    document.getElementById("f_constraint_file").value = "";
  }
  syncFromForm();
}

function updateConditionalFields() {
  const isHuber = state.loss === "huber";
  const isWeighted = state.loss === "weighted_mse";
  document.getElementById("lossContextBox").style.display = (isHuber || isWeighted) ? "" : "none";
  document.getElementById("wrap_huber_delta").style.display = isHuber ? "" : "none";
  document.getElementById("wrap_loss_weights").style.display = isWeighted ? "" : "none";

  const isSgd = state.optimizer === "sgd";
  const isRms = state.optimizer === "rmsprop";
  const isAdam = ["adamw", "adam", "nadam", "radam"].includes(state.optimizer);
  document.getElementById("wrap_momentum").style.display = (isSgd || isRms) ? "" : "none";
  document.getElementById("wrap_nesterov").style.display = isSgd ? "" : "none";
  document.getElementById("wrap_betas").style.display = isAdam ? "" : "none";

  const sc = state.scheduler;
  document.getElementById("wrap_scheduler_patience").style.display = sc === "plateau" ? "" : "none";
  document.getElementById("wrap_scheduler_factor").style.display = ["plateau", "step", "multistep", "exponential"].includes(sc) ? "" : "none";
  document.getElementById("wrap_warmup_epochs").style.display = sc === "linear_warmup" ? "" : "none";
  document.getElementById("wrap_step_size").style.display = sc === "step" ? "" : "none";
  document.getElementById("wrap_milestones").style.display = sc === "multistep" ? "" : "none";

  const cvToggle = document.getElementById("toggle_cv_enabled");
  document.getElementById("cvDetailsBox").style.display = cvToggle.checked ? "" : "none";

  const hasConstraints = (Array.isArray(state.constraint) && state.constraint.length > 0) || Boolean(state.constraint_file);
  const cToggle = document.getElementById("toggle_constraints_enabled");
  if (hasConstraints) cToggle.checked = true;
  document.getElementById("constraintsDetailsBox").style.display = cToggle.checked ? "" : "none";

  document.getElementById("wandbDetailsBox").style.display = state.wandb ? "" : "none";
  document.getElementById("wrap_input_range").style.display = state.input_transform === "signed_log_minmax" ? "" : "none";
  document.getElementById("wrap_target_range").style.display = state.target_scaling === "minmax" ? "" : "none";
}

function updateSummaryAndBadges() {
  const dataStatus = document.getElementById("dataFileStatus");
  const missing = !state.data_path || (dataFileCheck.checked && !dataFileCheck.is_file);
  document.querySelector("#stepperNav .step-btn").classList.toggle("warn", missing);
  dataStatus.className = "data-file-status";
  if (!state.data_path) {
    dataStatus.textContent = "Required for training";
    dataStatus.classList.add("badge-warn");
  } else if (dataFileCheck.is_file) {
    const size = dataFileCheck.size_mb != null ? ` (${dataFileCheck.size_mb} MB)` : "";
    dataStatus.innerHTML = icon("check");
    dataStatus.append(document.createTextNode(`File found${size}`));
    dataStatus.classList.add("badge-ok");
  } else if (dataFileCheck.checked) {
    dataStatus.textContent = dataFileCheck.is_dir ? "Path is a folder" : "File not found";
    dataStatus.classList.add("badge-err");
  } else {
    dataStatus.textContent = "Checking…";
    dataStatus.classList.add("badge-warn");
  }
  const wLabel = state.workers === -1 ? "auto" : state.workers;
  const prepLabel = [];
  if (state.val_data_path) prepLabel.push("fixed val");
  if (state.input_transform !== "none") prepLabel.push(state.input_transform);
  if (state.target_scaling !== "standard") prepLabel.push(`target:${state.target_scaling}`);
  document.getElementById("advDataSummary").textContent = prepLabel.length
    ? `${prepLabel.join(" · ")} · workers: ${wLabel}`
    : `workers: ${wLabel} · seed: ${state.seed} · save_every: ${state.save_every}`;
  document.getElementById("advTrainingSummary").textContent =
    `decay ${state.weight_decay} · clip ${state.grad_clip} · accum ${state.grad_accum_steps}`;
  document.getElementById("checkpointSuggestion").textContent =
    `${(state.output_dir || ".").replace(/[\\/]+$/, "")}/best_checkpoint`;
  document.querySelectorAll(".number-presets .pill").forEach(p => {
    const match = p.getAttribute("onclick").match(/setVal\('([^']+)',\s*([\d.eE+-]+)\)/);
    if (match) p.classList.toggle("active", Number(document.getElementById(match[1]).value) === Number(match[2]));
  });
}

function parseBoundsPair(raw) {
  if (Array.isArray(raw)) {
    const nums = raw.map(Number).filter(Number.isFinite);
    return nums.length === 2 ? nums : null;
  }
  const s = String(raw || "").trim();
  if (!s) return null;
  const parts = s.split(/[\s,]+/).filter(Boolean).map(Number);
  if (parts.length !== 2 || !parts.every(Number.isFinite)) return null;
  return parts;
}

function applyStateToDOM() {
  const numOrText = [
    "model", "batch_size", "lr", "epochs", "patience", "weight_decay",
    "grad_clip", "grad_accum_steps", "huber_delta", "loss_weights",
    "momentum", "betas", "scheduler_factor", "scheduler_patience",
    "min_lr", "warmup_epochs", "step_size", "milestones", "cv", "cv_bins",
    "data_path", "val_data_path", "output_dir", "cache_dir", "resume",
    "save_every", "workers", "seed", "input_channels", "input_range",
    "target_range", "project_name", "run_name", "constraint_file"
  ];
  numOrText.forEach(k => {
    const el = document.getElementById(`f_${k}`);
    if (el) el.value = state[k] !== undefined && state[k] !== null ? state[k] : "";
  });

  document.getElementById("f_import_modules").value = Array.isArray(state.import_modules)
    ? state.import_modules.join(", ")
    : (state.import_modules || "");

  document.getElementById("f_constraint").value = Array.isArray(state.constraint)
    ? state.constraint.join("; ")
    : (state.constraint || "");

  document.getElementById("f_constraint_weight").value = Array.isArray(state.constraint_weight)
    ? state.constraint_weight.join(", ")
    : (state.constraint_weight !== undefined ? state.constraint_weight : "0.1");

  const bools = [
    "pretrained", "nesterov", "cv_stratify", "fresh", "deterministic",
    "single_channel", "allow_pickle", "compile", "no_tf32", "wandb", "wandb_watch"
  ];
  bools.forEach(k => {
    const el = document.getElementById(`f_${k}`);
    if (el) el.checked = Boolean(state[k]);
  });

  [
    "loss", "selection_metric", "optimizer", "scheduler", "cache_validate",
    "precision", "constraint_reduction", "input_transform", "target_scaling"
  ].forEach(k => {
    const container = document.getElementById(`pills_${k}`);
    if (container) {
      container.querySelectorAll(".pill").forEach(p => {
        p.classList.toggle("active", p.getAttribute("data-val") === String(state[k]));
      });
    }
  });

  document.getElementById("toggle_cv_enabled").checked = Number(state.cv) >= 2;
  clearTimeout(pathCheckTimer);
  const generation = ++pathCheckGeneration;
  dataFileCheck = { checked: false, exists: false, is_file: false, size_mb: null };
  updateConditionalFields();
  updateSummaryAndBadges();
  renderModelGrid();
  renderYamlPreview();
  if (state.data_path) verifyDataPath(state.data_path, generation);
}

function readDOMToState() {
  const getNum = (id, fallback) => {
    const v = parseFloat(document.getElementById(id).value);
    return Number.isFinite(v) ? v : fallback;
  };
  const getInt = (id, fallback) => {
    const v = parseInt(document.getElementById(id).value, 10);
    return Number.isFinite(v) ? v : fallback;
  };
  const getStr = (id) => (document.getElementById(id).value || "").trim();
  const getBool = (id) => Boolean(document.getElementById(id).checked);

  state.model = getStr("f_model") || "cnn";
  state.pretrained = getBool("f_pretrained");
  state.import_modules = getStr("f_import_modules")
    ? getStr("f_import_modules").split(",").map(s => s.trim()).filter(Boolean)
    : [];

  state.batch_size = getInt("f_batch_size", 128);
  state.lr = getNum("f_lr", 0.001);
  state.epochs = getInt("f_epochs", 1000);
  state.patience = getInt("f_patience", 20);
  state.weight_decay = getNum("f_weight_decay", 0.0001);
  state.grad_clip = getNum("f_grad_clip", 1.0);
  state.grad_accum_steps = getInt("f_grad_accum_steps", 1);

  state.huber_delta = getNum("f_huber_delta", 1.0);
  state.loss_weights = getStr("f_loss_weights");

  state.momentum = getNum("f_momentum", 0.9);
  state.nesterov = getBool("f_nesterov");
  state.betas = getStr("f_betas") || "0.9,0.999";

  state.scheduler_factor = getNum("f_scheduler_factor", state.scheduler === "exponential" ? 0.95 : 0.5);
  state.scheduler_patience = getInt("f_scheduler_patience", 10);
  state.min_lr = getNum("f_min_lr", 1e-6);
  state.warmup_epochs = getInt("f_warmup_epochs", 5);
  state.step_size = getInt("f_step_size", 30);
  state.milestones = getStr("f_milestones");

  if (document.getElementById("toggle_cv_enabled").checked) {
    const rawCv = getInt("f_cv", NaN);
    state.cv = Number.isFinite(rawCv) ? rawCv : 0;
  } else {
    state.cv = 0;
  }
  state.cv_stratify = getBool("f_cv_stratify");
  state.cv_bins = getInt("f_cv_bins", 10);

  state.data_path = getStr("f_data_path");
  state.val_data_path = getStr("f_val_data_path");
  state.output_dir = getStr("f_output_dir");
  state.cache_dir = getStr("f_cache_dir");
  state.resume = getStr("f_resume");
  state.save_every = getInt("f_save_every", 50);
  state.fresh = getBool("f_fresh");
  state.workers = getInt("f_workers", -1);
  state.seed = getInt("f_seed", 2025);
  state.deterministic = getBool("f_deterministic");
  state.single_channel = getBool("f_single_channel");
  const rawIc = getStr("f_input_channels");
  state.input_channels = rawIc && Number.isFinite(parseInt(rawIc, 10)) && parseInt(rawIc, 10) >= 1
    ? parseInt(rawIc, 10)
    : "";
  state.input_range = getStr("f_input_range");
  state.target_range = getStr("f_target_range");
  state.allow_pickle = getBool("f_allow_pickle");

  state.compile = getBool("f_compile");
  state.no_tf32 = getBool("f_no_tf32");
  state.wandb = getBool("f_wandb");
  state.wandb_watch = getBool("f_wandb_watch");
  state.project_name = getStr("f_project_name");
  state.run_name = getStr("f_run_name");

  state.constraint = getStr("f_constraint")
    ? getStr("f_constraint").split(/[;\n]+/).map(s => s.trim()).filter(Boolean)
    : [];
  state.constraint_file = getStr("f_constraint_file");
  const cwRaw = getStr("f_constraint_weight");
  state.constraint_weight = cwRaw
    ? cwRaw.split(",").map(s => parseFloat(s.trim())).filter(Number.isFinite)
    : [0.1];
}

function buildEffectiveConfig() {
  const cfg = {
    model: state.model,
    pretrained: state.pretrained,
    batch_size: state.batch_size,
    lr: state.lr,
    epochs: state.epochs,
    patience: state.patience,
    weight_decay: state.weight_decay,
    grad_clip: state.grad_clip,
    grad_accum_steps: state.grad_accum_steps,
    loss: state.loss,
    optimizer: state.optimizer,
    scheduler: state.scheduler,
    cv: state.cv,
    cv_stratify: state.cv_stratify,
    cv_bins: state.cv_bins,
    workers: state.workers,
    seed: state.seed,
    deterministic: state.deterministic,
    cache_validate: state.cache_validate,
    precision: state.precision,
    compile: state.compile
  };
  if (state.no_tf32) cfg.no_tf32 = true;

  if (state.import_modules && state.import_modules.length > 0) cfg.import_modules = state.import_modules;
  if (state.selection_metric && state.selection_metric !== "loss") cfg.selection_metric = state.selection_metric;
  if (state.loss === "huber") cfg.huber_delta = state.huber_delta;
  if (state.loss === "weighted_mse" && state.loss_weights) cfg.loss_weights = state.loss_weights;

  if (state.optimizer === "sgd" || state.optimizer === "rmsprop") cfg.momentum = state.momentum;
  if (state.optimizer === "sgd" && state.nesterov) cfg.nesterov = true;
  if (["adamw", "adam", "nadam", "radam"].includes(state.optimizer) && state.betas !== "0.9,0.999") {
    cfg.betas = state.betas;
  }

  if (["plateau", "step", "multistep"].includes(state.scheduler)) {
    cfg.scheduler_factor = state.scheduler_factor;
  } else if (state.scheduler === "exponential" && state.scheduler_factor !== 0.95) {
    cfg.scheduler_factor = state.scheduler_factor;
  }
  if (state.scheduler === "plateau") cfg.scheduler_patience = state.scheduler_patience;
  if (state.min_lr !== 1e-6) cfg.min_lr = state.min_lr;
  if (state.scheduler === "linear_warmup") cfg.warmup_epochs = state.warmup_epochs;
  if (state.scheduler === "step") cfg.step_size = state.step_size;
  if (state.scheduler === "multistep" && state.milestones) cfg.milestones = state.milestones;

  if (state.data_path) cfg.data_path = state.data_path;
  if (state.val_data_path) cfg.val_data_path = state.val_data_path;
  if (state.output_dir) cfg.output_dir = state.output_dir;
  if (state.cache_dir) cfg.cache_dir = state.cache_dir;
  if (state.resume) cfg.resume = state.resume;
  if (state.save_every !== 50) cfg.save_every = state.save_every;
  if (state.fresh) cfg.fresh = true;
  if (state.single_channel) cfg.single_channel = true;
  if (state.input_channels !== "" && Number.isFinite(Number(state.input_channels)) && Number(state.input_channels) >= 1) {
    cfg.input_channels = parseInt(state.input_channels, 10);
  }
  if (state.input_transform && state.input_transform !== "none") {
    cfg.input_transform = state.input_transform;
    const ir = parseBoundsPair(state.input_range);
    if (ir) cfg.input_range = ir;
  }
  if (state.target_scaling && state.target_scaling !== "standard") {
    cfg.target_scaling = state.target_scaling;
    const tr = parseBoundsPair(state.target_range);
    if (tr) cfg.target_range = tr;
  }
  if (state.allow_pickle) cfg.allow_pickle = true;

  if (state.wandb) {
    cfg.wandb = true;
    if (state.wandb_watch) cfg.wandb_watch = true;
    if (state.project_name) cfg.project_name = state.project_name;
    if (state.run_name) cfg.run_name = state.run_name;
  }

  if (state.constraint && state.constraint.length > 0) {
    cfg.constraint = state.constraint;
    cfg.constraint_weight = state.constraint_weight;
    cfg.constraint_reduction = state.constraint_reduction;
  }
  if (state.constraint_file) {
    cfg.constraint_file = state.constraint_file;
    cfg.constraint_weight = state.constraint_weight;
    cfg.constraint_reduction = state.constraint_reduction;
  }

  for (const [k, v] of Object.entries(extraConfigKeys)) {
    const isEmptyObj = Boolean(v) && typeof v === "object" && !Array.isArray(v) && Object.keys(v).length === 0;
    if (cfg[k] === undefined && v !== null && v !== undefined && v !== "" && !(Array.isArray(v) && v.length === 0) && !isEmptyObj) {
      cfg[k] = v;
    }
  }

  return cfg;
}

function shellQuote(arg) {
  if (/^[a-zA-Z0-9_./:@%+=,-]+$/.test(arg)) return arg;
  return "'" + arg.replace(/'/g, "'\\''") + "'";
}

function updateCliPreview() {
  const cfgPath = (document.getElementById("configFilePath").value || "config.yaml").trim();
  const gpus = (document.getElementById("f_num_gpus").value || "").trim();
  const gpuFlag = gpus && parseInt(gpus, 10) > 0 ? ` --num_gpus ${parseInt(gpus, 10)}` : "";
  document.getElementById("cliPreview").textContent = `wavedl-train${gpuFlag} --config ${shellQuote(cfgPath)}`;
}

function setYamlEditNotice(manual) {
  yamlManuallyEdited = manual;
  const notice = document.getElementById("yamlEditNotice");
  if (!notice) return;
  if (manual) {
    notice.textContent = "Manual YAML edits active — click 'Apply to form' before editing form controls";
    notice.classList.add("warn");
  } else {
    notice.textContent = "Updates automatically as you change options";
    notice.classList.remove("warn");
  }
}

function onYamlEditorInput() {
  setYamlEditNotice(true);
}

function renderYamlPreview() {
  const c = buildEffectiveConfig();
  const fmtScalar = (v) => {
    if (typeof v === "boolean") return v ? "true" : "false";
    if (v === null || v === undefined) return "null";
    if (typeof v === "number") return Number.isFinite(v) ? String(v) : "null";
    const s = String(v);
    const reserved = /^(true|false|yes|no|on|off|y|n|null|none|nan|\.nan|inf|\.inf|\+\.inf|-\.inf)$/i.test(s);
    const safeUnquoted = /^[a-zA-Z0-9_./-]+$/.test(s) && (/^[a-zA-Z]/.test(s) || s.startsWith("./") || s.startsWith("../") || s.startsWith("/"));
    return safeUnquoted && !reserved ? s : JSON.stringify(s);
  };
  const isPlainObj = (v) => Boolean(v) && typeof v === "object" && !Array.isArray(v);
  const isEmptyVal = (v) => v === undefined || v === null || v === "" || (Array.isArray(v) && v.length === 0) || (isPlainObj(v) && Object.keys(v).length === 0);
  const fmtKey = (k) => {
    const s = String(k);
    const reserved = /^(true|false|yes|no|on|off|y|n|null|none|nan|\.nan|inf|\.inf|\+\.inf|-\.inf)$/i.test(s);
    return !reserved && /^[a-zA-Z_][a-zA-Z0-9_-]*$/.test(s) ? s : JSON.stringify(s);
  };
  const fmtFlow = (v) => {
    if (Array.isArray(v)) return `[${v.map(fmtFlow).join(", ")}]`;
    if (isPlainObj(v)) {
      return `{${Object.entries(v).map(([sk, sv]) => `${fmtKey(sk)}: ${fmtFlow(sv)}`).join(", ")}}`;
    }
    return fmtScalar(v);
  };
  const fmtVal = (v) => Array.isArray(v) ? `[${v.map(fmtFlow).join(", ")}]` : fmtScalar(v);
  const fmtEntry = (key, val, indent = 0) => {
    const pad = " ".repeat(indent);
    const k = fmtKey(key);
    if (isPlainObj(val)) {
      const entries = Object.entries(val);
      if (entries.length === 0) return `${pad}${k}: {}`;
      return `${pad}${k}:\n` + entries.map(([sk, sv]) => fmtEntry(sk, sv, indent + 2)).join("\n");
    }
    return `${pad}${k}: ${fmtVal(val)}`;
  };

  const groups = [
    ["MODEL", ["model", "model_kwargs", "pretrained", "import_modules"]],
    ["TRAINING HYPERPARAMETERS", ["batch_size", "lr", "epochs", "patience", "weight_decay", "grad_clip", "grad_accum_steps"]],
    ["LOSS FUNCTION", ["loss", "huber_delta", "loss_weights", "selection_metric"]],
    ["OPTIMIZER", ["optimizer", "momentum", "nesterov", "betas"]],
    ["LEARNING RATE SCHEDULER", ["scheduler", "scheduler_factor", "scheduler_patience", "min_lr", "warmup_epochs", "step_size", "milestones"]],
    ["CROSS-VALIDATION", ["cv", "cv_stratify", "cv_bins"]],
    ["DATA & OUTPUT", ["data_path", "val_data_path", "output_dir", "cache_dir", "resume", "save_every", "fresh", "workers", "seed", "deterministic", "cache_validate", "single_channel", "input_channels", "input_transform", "input_range", "target_scaling", "target_range", "allow_pickle"]],
    ["PERFORMANCE OPTIMIZATION", ["precision", "compile", "no_tf32"]],
    ["LOGGING & MONITORING", ["wandb", "wandb_watch", "project_name", "run_name"]],
    ["PHYSICAL CONSTRAINTS", ["constraint", "constraint_file", "constraint_weight", "constraint_reduction"]]
  ];

  const used = new Set();
  const lines = [
    "# WaveDL Configuration",
    "# Generated by WaveDL Studio",
    ""
  ];
  for (const [title, keys] of groups) {
    const present = keys.filter(k => !isEmptyVal(c[k]));
    if (present.length === 0) continue;
    const heading = title.toLowerCase().replace(/\b[a-z]/g, c => c.toUpperCase());
    lines.push(`# ── ${heading}`);
    for (const k of present) {
      used.add(k);
      lines.push(fmtEntry(k, c[k]));
    }
    lines.push("");
  }

  const extras = Object.keys(c).filter(k => !used.has(k) && !k.startsWith("_") && !isEmptyVal(c[k]));
  if (extras.length > 0) {
    lines.push("# ── Additional Options");
    for (const k of extras) {
      lines.push(fmtEntry(k, c[k]));
    }
    lines.push("");
  }

  document.getElementById("yamlEditor").value = lines.join("\n").trimEnd() + "\n";
  setYamlEditNotice(false);
  updateCliPreview();
}

function syncFromForm() {
  document.querySelectorAll('input[inputmode="decimal"]').forEach(input => {
    if (input.value.includes(",")) {
      const start = input.selectionStart;
      const end = input.selectionEnd;
      input.value = input.value.replace(/,/g, ".");
      if (start !== null && end !== null && document.activeElement === input) {
        input.setSelectionRange(start, end);
      }
    }
  });
  readDOMToState();
  updateConditionalFields();
  updateSummaryAndBadges();
  renderYamlPreview();
}

function normalizeLoadedConfig(rawCfg) {
  const incoming = Object.assign({}, rawCfg || {});
  if (incoming.import !== undefined && incoming.import_modules === undefined) {
    incoming.import_modules = incoming.import;
    delete incoming.import;
  }
  if (incoming.mixed_precision !== undefined && incoming.precision === undefined) {
    incoming.precision = incoming.mixed_precision;
    delete incoming.mixed_precision;
  }
  if (incoming.precision === false) {
    incoming.precision = "no";
  }
  if (typeof incoming.loss === "string") {
    const lossMap = { l1: "mae", logcosh: "log_cosh" };
    const lowLoss = incoming.loss.toLowerCase();
    if (lossMap[lowLoss]) incoming.loss = lossMap[lowLoss];
  }
  if (typeof incoming.import_modules === "string") {
    incoming.import_modules = incoming.import_modules.split(",").map(s => s.trim()).filter(Boolean);
  }
  if (typeof incoming.constraint === "string") {
    incoming.constraint = incoming.constraint.split(/[;\n]+/).map(s => s.trim()).filter(Boolean);
  }
  if (typeof incoming.constraint_weight === "number") {
    incoming.constraint_weight = [incoming.constraint_weight];
  } else if (typeof incoming.constraint_weight === "string") {
    incoming.constraint_weight = incoming.constraint_weight
      .split(",")
      .map(s => parseFloat(s.trim()))
      .filter(Number.isFinite);
  }
  ["betas", "milestones", "loss_weights"].forEach(k => {
    if (Array.isArray(incoming[k])) {
      incoming[k] = incoming[k].join(",");
    }
  });
  ["input_range", "target_range"].forEach(k => {
    if (Array.isArray(incoming[k])) {
      incoming[k] = incoming[k].join(", ");
    }
  });

  const merged = JSON.parse(JSON.stringify(DEFAULTS));
  const extra = {};
  for (const [k, v] of Object.entries(incoming)) {
    if (v === null || v === undefined) continue;
    if (Object.prototype.hasOwnProperty.call(DEFAULTS, k)) {
      merged[k] = v;
    } else if (!k.startsWith("_")) {
      extra[k] = v;
    }
  }
  if (merged.scheduler === "exponential" && incoming.scheduler_factor == null) {
    merged.scheduler_factor = 0.95;
  }

  return { config: merged, extra };
}

function applyNormalizedConfig(normalized) {
  state = normalized.config;
  extraConfigKeys = normalized.extra;
  const hasConstraints = (Array.isArray(state.constraint) && state.constraint.length > 0) || Boolean(state.constraint_file);
  document.getElementById("toggle_constraints_enabled").checked = hasConstraints;
  applyStateToDOM();
}

async function loadConfigFromFile(silent = false) {
  const path = document.getElementById("configFilePath").value.trim() || "config.yaml";
  try {
    const res = await fetch(`/api/config?path=${encodeURIComponent(path)}`, {
      headers: authHeaders()
    });
    if (handleAuthFailure(res)) return;
    const data = await res.json();
    if (!res.ok) {
      if (!silent) showToast(data.error || "Could not load config", true);
      return;
    }
    applyNormalizedConfig(normalizeLoadedConfig(data.config || {}));
    if (!silent) showToast(`Loaded ${path}`);
  } catch (e) {
    if (!silent) showToast(`Error loading config: ${e}`, true);
  }
}

async function saveConfigToFile() {
  const path = document.getElementById("configFilePath").value.trim() || "config.yaml";
  const rawYaml = document.getElementById("yamlEditor").value;
  try {
    const res = await fetch("/api/config", {
      method: "POST",
      headers: postHeaders(),
      body: JSON.stringify({ path, raw_yaml: rawYaml })
    });
    if (handleAuthFailure(res)) return false;
    const data = await res.json();
    if (!res.ok) {
      showToast(data.error || "Failed to save config", true);
      return false;
    }
    showToast(`Saved config to ${data.path}`);
    return true;
  } catch (e) {
    showToast(`Error saving config: ${e}`, true);
    return false;
  }
}

async function applyYamlToForm() {
  const rawYaml = document.getElementById("yamlEditor").value;
  try {
    const res = await fetch("/api/config/parse", {
      method: "POST",
      headers: postHeaders(),
      body: JSON.stringify({ raw_yaml: rawYaml })
    });
    if (handleAuthFailure(res)) return;
    if (res.status === 404) {
      const saved = await saveConfigToFile();
      if (saved) await loadConfigFromFile(true);
      return;
    }
    const data = await res.json();
    if (!res.ok) {
      showToast(data.error || "Invalid YAML", true);
      return;
    }
    applyNormalizedConfig(normalizeLoadedConfig(data.config || {}));
    showToast("Synced YAML edits into form");
  } catch (e) {
    showToast(`Failed to parse YAML: ${e}`, true);
  }
}

function resetDefaults() {
  state = JSON.parse(JSON.stringify(DEFAULTS));
  extraConfigKeys = {};
  dataFileCheck = { checked: false, exists: false, is_file: false, size_mb: null };
  document.getElementById("f_num_gpus").value = "";
  document.getElementById("toggle_constraints_enabled").checked = false;
  applyStateToDOM();
  showToast("Reset to WaveDL default configuration");
}

async function copyTextWithFallback(text, successMsg) {
  try {
    if (navigator.clipboard && window.isSecureContext) {
      await navigator.clipboard.writeText(text);
      showToast(successMsg);
      return;
    }
  } catch (_) {}
  const ta = document.createElement("textarea");
  ta.value = text;
  ta.setAttribute("readonly", "");
  ta.style.position = "fixed";
  ta.style.opacity = "0";
  document.body.appendChild(ta);
  ta.select();
  try {
    document.execCommand("copy");
    showToast(successMsg);
  } catch (_) {
    showToast("Could not copy automatically — select text and press Ctrl/Cmd+C", true);
  } finally {
    document.body.removeChild(ta);
  }
}

function copyYaml() {
  copyTextWithFallback(document.getElementById("yamlEditor").value, "Copied YAML to clipboard");
}

function copyCli() {
  copyTextWithFallback(document.getElementById("cliPreview").textContent, "Copied CLI command to clipboard");
}

function setJobButtonsDisabled(running) {
  ["runBtn", "step4RunBtn", "step5TestBtn", "step5ExportBtn"].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.disabled = running;
  });
}

function validateTrainingConfig(cfg) {
  if (cfg.pretrained && modelSupportsPretrained(cfg.model) === false) {
    return `Model '${cfg.model}' does not support pretrained=true (no pretrained weights available).`;
  }
  if (cfg.fresh && cfg.resume) {
    return "Cannot enable both 'Start Fresh' and 'Resume From Checkpoint'.";
  }
  const ic = cfg.input_channels !== "" && cfg.input_channels !== null && cfg.input_channels !== undefined
    ? Number(cfg.input_channels)
    : null;
  if (cfg.single_channel && ic !== null && ic > 1) {
    return "--single_channel conflicts with --input_channels > 1.";
  }
  if (cfg.input_transform === "signed_log_minmax") {
    const ir = parseBoundsPair(cfg.input_range);
    if (!ir || ir[0] >= ir[1]) {
      return "signed_log_minmax requires valid input_range bounds (MIN < MAX).";
    }
  }
  if (cfg.target_scaling === "minmax") {
    const tr = parseBoundsPair(cfg.target_range);
    if (!tr || tr[0] >= tr[1]) {
      return "minmax target_scaling requires valid target_range bounds (MIN < MAX).";
    }
  }
  const cvToggleOn = Boolean(document.getElementById("toggle_cv_enabled")?.checked);
  if ((cvToggleOn && !yamlManuallyEdited) || Number(cfg.cv) === 1 || Number(cfg.cv) < 0) {
    if (!Number.isInteger(Number(cfg.cv)) || Number(cfg.cv) < 2) {
      return "K-fold cross-validation (--cv) requires an integer >= 2 folds.";
    }
  }
  if (Number(cfg.cv) >= 2) {
    if (cfg.resume) {
      return "K-fold cross-validation (--cv) cannot be combined with --resume.";
    }
    if ((Array.isArray(cfg.constraint) && cfg.constraint.length > 0) || cfg.constraint_file) {
      return "K-fold cross-validation (--cv) does not support physical constraints.";
    }
    if (Number(cfg.grad_accum_steps) > 1) {
      return "K-fold cross-validation (--cv) does not support grad_accum_steps > 1.";
    }
    if (cfg.selection_metric && cfg.selection_metric !== "loss") {
      return "K-fold cross-validation (--cv) only supports selection_metric='loss'.";
    }
    const usesPreproc = Boolean(
      String(cfg.data_path || "").toLowerCase().endsWith(".txt") ||
      cfg.val_data_path ||
      (cfg.input_transform && cfg.input_transform !== "none") ||
      (cfg.target_scaling && cfg.target_scaling !== "standard") ||
      (ic !== null && ic > 1)
    );
    if (usesPreproc) {
      return "Cross-validation does not support shard manifests, fixed validation sets, custom preprocessing, or multi-channel overrides.";
    }
    const modelMeta = MODEL_CATALOG.find(m => m.name === cfg.model);
    if (cfg.cv_stratify && modelMeta && modelMeta.dims.includes("field")) {
      return "Stratified cross-validation (--cv_stratify) is only supported for vector targets, not dense 2D field models.";
    }
  }
  return null;
}

async function startTraining() {
  if (wasJobRunning) {
    showToast("A WaveDL job is already running. Stop it before starting a new job.", true);
    return;
  }

  const rawYaml = document.getElementById("yamlEditor").value;
  let effectiveForValidation = state;
  if (yamlManuallyEdited) {
    try {
      const parseRes = await fetch("/api/config/parse", {
        method: "POST",
        headers: postHeaders(),
        body: JSON.stringify({ raw_yaml: rawYaml })
      });
      if (handleAuthFailure(parseRes)) return;
      const parseData = await parseRes.json();
      if (!parseRes.ok) {
        showToast(parseData.error || "Invalid YAML in editor", true);
        return;
      }
      effectiveForValidation = normalizeLoadedConfig(parseData.config || {}).config;
    } catch (e) {
      showToast(`Failed to validate YAML: ${e}`, true);
      return;
    }
  }

  const errMsg = validateTrainingConfig(effectiveForValidation);
  if (errMsg) {
    showToast(errMsg, true);
    return;
  }

  const path = document.getElementById("configFilePath").value.trim() || "config.yaml";
  const gpus = parseInt(document.getElementById("f_num_gpus").value, 10);

  setConsoleDrawer(true);
  try {
    const res = await fetch("/api/train/start", {
      method: "POST",
      headers: postHeaders(),
      body: JSON.stringify({
        path,
        raw_yaml: rawYaml,
        num_gpus: Number.isFinite(gpus) && gpus > 0 ? gpus : null
      })
    });
    if (handleAuthFailure(res)) return;
    const data = await res.json();
    if (!res.ok) {
      showToast(data.error || "Failed to start training", true);
      return;
    }
    pollGeneration += 1;
    logOffset = 0;
    activeJobId = data.job_id !== undefined ? data.job_id : null;
    document.getElementById("consoleOutput").textContent = "";
    document.getElementById("consoleProgress").style.display = "none";
    showToast("Saved config & started wavedl-train!");
    checkTrainingStatus();
  } catch (e) {
    showToast(`Launch failed: ${e}`, true);
  }
}

async function startTest(mode) {
  if (wasJobRunning) {
    showToast("A WaveDL job is already running. Stop it before starting a new job.", true);
    return;
  }
  const val = id => (document.getElementById(id).value || "").trim();
  const payload = {
    mode,
    checkpoint: val("t_checkpoint"),
    data_path: val("t_data_path"),
    output_dir: val("t_output_dir")
  };
  const rawMods = val("t_import_modules");
  if (rawMods) {
    payload.import_modules = rawMods.split(",").map(s => s.trim()).filter(Boolean);
  }
  if (document.getElementById("t_allow_pickle").checked) {
    payload.allow_pickle = true;
  }
  if (document.getElementById("t_no_tf32").checked) {
    payload.no_tf32 = true;
  }
  if (document.getElementById("t_no_denorm").checked) {
    payload.no_denorm = true;
  }
  const parseStrictPosInt = (raw, label) => {
    if (!/^\d+$/.test(raw)) {
      showToast(`${label} must be a positive integer.`, true);
      return null;
    }
    const n = parseInt(raw, 10);
    if (!Number.isFinite(n) || n < 1) {
      showToast(`${label} must be a positive integer.`, true);
      return null;
    }
    return n;
  };
  const rawIc = val("t_input_channels");
  if (rawIc) {
    const ic = parseStrictPosInt(rawIc, "Input channels");
    if (ic === null) return;
    payload.input_channels = ic;
  }
  const rawBs = val("t_batch_size");
  if (rawBs) {
    const bs = parseStrictPosInt(rawBs, "Batch size");
    if (bs === null) return;
    payload.batch_size = bs;
  }
  const rawOpset = val("t_export_opset");
  if (rawOpset) {
    const opset = parseStrictPosInt(rawOpset, "ONNX opset");
    if (opset === null) return;
    payload.export_opset = opset;
  }
  const fmt = val("t_plot_format");
  if (fmt) payload.plot_format = fmt;
  const inKey = val("t_input_key");
  if (inKey) payload.input_key = inKey;
  const outKey = val("t_output_key");
  if (outKey) payload.output_key = outKey;

  setConsoleDrawer(true);
  try {
    const res = await fetch("/api/test/start", {
      method: "POST",
      headers: postHeaders(),
      body: JSON.stringify(payload)
    });
    if (handleAuthFailure(res)) return;
    const data = await res.json();
    if (!res.ok) {
      showToast(data.error || `Failed to start ${mode}`, true);
      return;
    }
    pollGeneration += 1;
    logOffset = 0;
    activeJobId = data.job_id !== undefined ? data.job_id : null;
    document.getElementById("consoleOutput").textContent = "";
    document.getElementById("consoleProgress").style.display = "none";
    showToast(mode === "export" ? "Exporting model to ONNX..." : "Started wavedl-test!");
    checkTrainingStatus();
  } catch (e) {
    showToast(`Launch failed: ${e}`, true);
  }
}

async function stopTraining() {
  const stopBtn = document.getElementById("stopBtn");
  const stopLabel = document.getElementById("stopBtnLabel");
  stopBtn.disabled = true;
  stopLabel.textContent = "Stopping…";
  showToast("Sending interrupt signal (allowing graceful checkpoint save)...");
  try {
    const res = await fetch("/api/train/stop", {
      method: "POST",
      headers: postHeaders(),
      body: "{}"
    });
    if (handleAuthFailure(res)) return;
    if (!res.ok) {
      let errMsg = `Failed to stop job (HTTP ${res.status})`;
      try {
        const data = await res.json();
        if (data && data.error) errMsg = data.error;
      } catch (_) {}
      showToast(errMsg, true);
      return;
    }
    checkTrainingStatus();
  } catch (e) {
    showToast(`Failed to stop: ${e}`, true);
  } finally {
    stopBtn.disabled = false;
    stopLabel.textContent = "Stop";
  }
}

async function checkTrainingStatus() {
  if (statusPollInFlight) return;
  if (pollTimer) {
    clearTimeout(pollTimer);
    pollTimer = null;
  }
  statusPollInFlight = true;
  const myGen = pollGeneration;
  const reqOffset = logOffset;
  try {
    const res = await fetch(`/api/train/status?offset=${reqOffset}`, {
      headers: authHeaders()
    });
    if (!res.ok) {
      if (handleAuthFailure(res)) return;
      if (wasJobRunning) pollTimer = setTimeout(checkTrainingStatus, 1500);
      return;
    }
    const data = await res.json();
    if (myGen !== pollGeneration) {
      // A newer job was launched while this request was in flight; ignore stale response
      pollTimer = setTimeout(checkTrainingStatus, 50);
      return;
    }

    const consoleEl = document.getElementById("consoleOutput");
    const progressEl = document.getElementById("consoleProgress");

    if (data.job_id !== undefined && activeJobId !== null && data.job_id !== activeJobId) {
      activeJobId = data.job_id;
      logOffset = 0;
      consoleEl.textContent = "";
      pollTimer = setTimeout(checkTrainingStatus, 50);
      return;
    }
    if (data.job_id !== undefined) {
      activeJobId = data.job_id;
    }

    if (data.logs && data.logs.length > 0 && data.next_offset > logOffset) {
      if (reqOffset === 0) consoleEl.textContent = "";
      let combined = consoleEl.textContent + data.logs.join("\n") + "\n";
      if (combined.length > 250000) {
        const cut = combined.indexOf("\n", combined.length - 200000);
        combined = cut >= 0 ? combined.slice(cut + 1) : combined.slice(-200000);
      }
      consoleEl.textContent = combined;
      consoleEl.scrollTop = consoleEl.scrollHeight;
      document.getElementById("consoleLatest").textContent = combined.trimEnd().split("\n").pop() || "Not started";
      logOffset = data.next_offset;
    }

    if (progressEl) {
      if (data.running && data.progress) {
        progressEl.textContent = data.progress;
        progressEl.style.display = "block";
      } else {
        progressEl.textContent = "";
        progressEl.style.display = "none";
      }
    }

    const badge = document.getElementById("trainStatusBadge");
    const runBtn = document.getElementById("runBtn");
    const stopBtn = document.getElementById("stopBtn");
    const elapsedEl = document.getElementById("trainElapsed");

    elapsedEl.textContent = data.elapsed !== null ? `(${data.elapsed}s)` : "";

    if (data.running) {
      if (!wasJobRunning) setConsoleDrawer(true);
      wasJobRunning = true;
      setJobButtonsDisabled(true);
      badge.className = "status-pill status-running";
      badge.textContent = `Running (PID ${data.pid})`;
      runBtn.style.display = "none";
      stopBtn.style.display = "inline-flex";
      pollTimer = setTimeout(checkTrainingStatus, 600);
    } else {
      wasJobRunning = false;
      setJobButtonsDisabled(false);
      runBtn.style.display = "inline-flex";
      stopBtn.style.display = "none";
      if (data.exit_code === 0) {
        badge.className = "status-pill status-ok";
        badge.textContent = "Completed";
      } else if (data.exit_code !== null && data.exit_code !== undefined) {
        badge.className = "status-pill status-err";
        badge.textContent = `Failed (${data.exit_code})`;
      } else {
        badge.className = "status-pill status-idle";
        badge.textContent = "Idle";
      }
    }
  } catch (_) {
    if (wasJobRunning) {
      pollTimer = setTimeout(checkTrainingStatus, 1500);
    }
  } finally {
    statusPollInFlight = false;
  }
}

function clearConsole() {
  document.getElementById("consoleOutput").textContent = "";
  document.getElementById("consoleLatest").textContent = "Console cleared";
  const progressEl = document.getElementById("consoleProgress");
  if (progressEl) {
    progressEl.textContent = "";
    progressEl.style.display = "none";
  }
}

// File / Directory Browser Modal
let browserTargetInput = null;
let browserMode = "file";
let currentBrowseDir = "";
let parentBrowseDir = "";
let workspaceRootDir = "";

async function openBrowser(inputId, mode) {
  browserTargetInput = inputId;
  browserMode = mode;
  document.getElementById("browserTitle").textContent =
    mode === "dir" ? "Select Folder" : "Select File";
  document.getElementById("browserSelectDirBtn").style.display =
    mode === "dir" ? "inline-flex" : "none";
  document.getElementById("browserModal").classList.add("open");
  const curVal = document.getElementById(inputId).value.trim();
  const ok = await fetchBrowse(curVal || "", Boolean(curVal));
  if (!ok && curVal) {
    await fetchBrowse("");
  }
}

function closeBrowser() {
  document.getElementById("browserModal").classList.remove("open");
}

async function fetchBrowse(dir, silentOnError = false) {
  try {
    const res = await fetch(`/api/browse?dir=${encodeURIComponent(dir)}`, {
      headers: authHeaders()
    });
    if (handleAuthFailure(res)) {
      closeBrowser();
      return false;
    }
    const data = await res.json();
    if (!res.ok) {
      if (!silentOnError) showToast(data.error || "Failed to browse directory", true);
      return false;
    }
    currentBrowseDir = data.current_dir;
    parentBrowseDir = data.parent_dir;
    workspaceRootDir = data.workspace_root;
    document.getElementById("browserCurrentDir").textContent = currentBrowseDir;

    const list = document.getElementById("browserList");
    list.textContent = "";
    if (!data.entries || data.entries.length === 0) {
      const empty = document.createElement("div");
      empty.style.padding = "14px";
      empty.style.color = "var(--muted)";
      empty.textContent = "No files or folders found.";
      list.appendChild(empty);
      return true;
    }
    data.entries.forEach(item => {
      const row = document.createElement("div");
      row.className = "file-row";
      const left = document.createElement("span");
      const right = document.createElement("span");
      right.style.fontSize = "12px";

      if (item.is_dir) {
        left.innerHTML = icon("folder");
        const strong = document.createElement("strong");
        strong.textContent = `${item.name}/`;
        left.appendChild(strong);
        right.style.color = "var(--muted)";
        right.textContent = "Open →";
        row.addEventListener("click", () => fetchBrowse(item.abs_path));
      } else if (browserMode === "dir") {
        left.innerHTML = icon("file");
        left.append(document.createTextNode(item.name));
        row.style.cursor = "default";
        row.style.opacity = "0.6";
      } else {
        left.innerHTML = icon("file");
        left.append(document.createTextNode(item.name));
        right.style.color = "var(--brand-dark)";
        right.style.fontWeight = "600";
        right.textContent = "Select";
        if (browserTargetInput === "configFilePath" && !/\.ya?ml$/i.test(item.name)) {
          row.style.opacity = "0.45";
          row.style.cursor = "default";
          right.textContent = "";
        } else {
          row.addEventListener("click", () => pickFile(item.path));
        }
      }
      row.appendChild(left);
      row.appendChild(right);
      list.appendChild(row);
    });
    return true;
  } catch (e) {
    if (!silentOnError) showToast(`Failed to browse directory: ${e}`, true);
    return false;
  }
}

function browseUp() {
  if (parentBrowseDir) fetchBrowse(parentBrowseDir);
}

function browseRoot() {
  fetchBrowse(workspaceRootDir || "");
}

function pickFile(path) {
  if (browserTargetInput) {
    document.getElementById(browserTargetInput).value = path;
    if (browserTargetInput === "configFilePath") loadConfigFromFile();
    else if (browserTargetInput === "f_data_path") onDataPathChange();
    else if (!browserTargetInput.startsWith("t_")) syncFromForm();
  }
  closeBrowser();
}

function chooseCurrentDir() {
  if (browserTargetInput && currentBrowseDir) {
    const isWin = currentBrowseDir.includes("\\");
    const sep = isWin ? "\\" : "/";
    const prefix = workspaceRootDir.replace(/[\\/]+$/, "") + sep;
    const matchesPrefix = isWin
      ? currentBrowseDir.toLowerCase().startsWith(prefix.toLowerCase())
      : currentBrowseDir.startsWith(prefix);
    const matchesRoot = isWin
      ? currentBrowseDir.toLowerCase() === workspaceRootDir.toLowerCase()
      : currentBrowseDir === workspaceRootDir;
    const rel = matchesPrefix
      ? currentBrowseDir.slice(prefix.length)
      : (matchesRoot ? "." : currentBrowseDir);
    document.getElementById(browserTargetInput).value = rel;
    if (browserTargetInput === "t_checkpoint") tCheckpointManual = true;
    else if (browserTargetInput === "f_output_dir") onOutputDirChange();
    else if (!browserTargetInput.startsWith("t_")) syncFromForm();
  }
  closeBrowser();
}

function showToast(msg, isErr = false) {
  const t = document.getElementById("toast");
  t.textContent = msg;
  t.style.background = isErr ? "var(--danger)" : "var(--brand-dark)";
  t.style.display = "block";
  clearTimeout(t._timer);
  t._timer = setTimeout(() => { t.style.display = "none"; }, isErr ? 5000 : 2600);
}

window.addEventListener("keydown", (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "s") {
    e.preventDefault();
    saveConfigToFile();
  } else if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "o") {
    e.preventDefault();
    loadConfigFromFile();
  } else if ((e.metaKey || e.ctrlKey) && e.key === "Enter") {
    e.preventDefault();
    if (!wasJobRunning) startTraining();
  } else if (e.key === "Escape") {
    closeBrowser();
  }
});

init();

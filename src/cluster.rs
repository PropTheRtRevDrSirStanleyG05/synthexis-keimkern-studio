//! General device clustering + hardware optimization.
//!
//! Universal by design: any device that can report capabilities (or be
//! probed) can join the pool — Stanley's fleet gets named profiles with
//! known quirks (N4000 no-AVX, i3 AVX1-only, phone RAM-Boost virtual RAM),
//! unknown devices get a generic profile derived purely from their probe.
//! The custom OS project owns appliance/boot concerns; this module is the
//! app-level clustering logic: discovery registry, capability probe,
//! tensor-split allocation, MoE placement, hot-swap, tier selection,
//! KV-cache defaults, swap guards, shard pre-caching, weak-node roles.

use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const GB: u64 = 1_000_000_000;

// ---------------------------------------------------------------- transport
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum Transport {
    /// `adb forward` / reverse over USB or Wi-Fi ADB (zero-install phone nodes).
    AdbForward,
    /// USB NCM gadget ethernet (direct cable link, low latency).
    UsbNcm,
    /// mDNS/Bonjour `_keimkern._tcp` service discovery on LAN.
    Mdns,
    /// WireGuard overlay (remote nodes, encrypted).
    WireGuard,
    /// Plain LAN TCP (manual IP).
    LanTcp,
    /// In-process / simulated node (tests, single-device pool).
    Local,
}
impl Transport {
    pub fn name(self) -> &'static str {
        match self {
            Transport::AdbForward => "adb-forward",
            Transport::UsbNcm => "usb-ncm",
            Transport::Mdns => "mdns",
            Transport::WireGuard => "wireguard",
            Transport::LanTcp => "lan-tcp",
            Transport::Local => "local",
        }
    }
    /// Typical usable link bandwidth (Gbps) when unmeasured; measured wins.
    pub fn typical_gbps(self) -> f64 {
        match self {
            Transport::Local => 100.0,
            Transport::UsbNcm => 0.9,
            Transport::AdbForward => 0.35,
            Transport::Mdns | Transport::LanTcp => 0.8,
            Transport::WireGuard => 0.15,
        }
    }
    pub fn latency_ms(self) -> f64 {
        match self {
            Transport::Local => 0.01,
            Transport::UsbNcm => 0.4,
            Transport::AdbForward => 2.0,
            Transport::Mdns | Transport::LanTcp => 1.5,
            Transport::WireGuard => 25.0,
        }
    }
}

// ---------------------------------------------------------------- ISA
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct IsaFeatures {
    pub avx: bool,
    pub avx2: bool,
    pub avx512: bool,
    pub fma: bool,
    pub neon: bool,
    /// ARM dot-product (SDOT/UDOT) — key int8 kernel path on phones.
    pub sdot: bool,
    pub sve: bool,
}
impl IsaFeatures {
    /// Kernel path label; never selects an ISA the node lacks (N4000 trap).
    pub fn kernel_path(&self) -> &'static str {
        if self.avx512 {
            "avx512"
        } else if self.avx2 {
            "avx2"
        } else if self.avx {
            "avx1" // i3-class: AVX without AVX2/FMA integer vectors
        } else if self.sdot {
            "neon-sdot"
        } else if self.neon {
            "neon"
        } else if self.sve {
            "sve"
        } else {
            "scalar" // N4000-class: SSE4.2 only, no AVX at all
        }
    }
    pub fn relative_speed(&self) -> f64 {
        match self.kernel_path() {
            "avx512" => 4.0,
            "avx2" => 2.6,
            "avx1" => 1.5,
            "neon-sdot" => 2.2,
            "sve" => 2.4,
            "neon" => 1.6,
            _ => 1.0,
        }
    }
}

/// Probe the local machine's ISA. Compile-time cfg keeps this portable.
pub fn probe_local_isa() -> IsaFeatures {
    #[cfg(target_arch = "x86_64")]
    {
        IsaFeatures {
            avx: std::is_x86_feature_detected!("avx"),
            avx2: std::is_x86_feature_detected!("avx2"),
            avx512: std::is_x86_feature_detected!("avx512f"),
            fma: std::is_x86_feature_detected!("fma"),
            ..Default::default()
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        IsaFeatures {
            neon: std::arch::is_aarch64_feature_detected!("neon"),
            sdot: std::arch::is_aarch64_feature_detected!("dotprod"),
            sve: std::arch::is_aarch64_feature_detected!("sve"),
            ..Default::default()
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        IsaFeatures::default()
    }
}

/// Total physical RAM from /proc/meminfo (Linux/Android); 0 if unknown.
pub fn probe_local_ram_bytes() -> u64 {
    if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("MemTotal:") {
                if let Some(kb) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb.parse::<u64>() {
                        return kb.saturating_mul(1024);
                    }
                }
            }
        }
    }
    0
}

/// Swap total from /proc/meminfo; the no-swap guard uses this.
pub fn probe_local_swap_bytes() -> u64 {
    if let Ok(text) = std::fs::read_to_string("/proc/meminfo") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("SwapTotal:") {
                if let Some(kb) = rest.split_whitespace().next() {
                    if let Ok(kb) = kb.parse::<u64>() {
                        return kb.saturating_mul(1024);
                    }
                }
            }
        }
    }
    0
}

/// Micro-benchmarks: memory bandwidth (GB/s) + dense matvec score.
/// Bounded work (~16 MiB traffic) so probing a weak node stays cheap.
pub fn benchmark_local() -> (f64, f64) {
    let n = 1usize << 20; // 4 MiB f32
    let src: Vec<f32> = (0..n).map(|i| i as f32 * 1e-6).collect();
    let mut dst = vec![0f32; n];
    let t = Instant::now();
    for _ in 0..4 {
        dst.copy_from_slice(&src);
    }
    let secs = t.elapsed().as_secs_f64().max(1e-9);
    let gbps = (4.0 * 2.0 * (n * 4) as f64) / secs / 1e9;
    // matvec 256x256, score = GFLOPS-ish
    let m = 256usize;
    let a: Vec<f32> = (0..m * m).map(|i| ((i % 97) as f32) * 0.001).collect();
    let x: Vec<f32> = (0..m).map(|i| i as f32 * 0.01).collect();
    let mut y = vec![0f32; m];
    let t = Instant::now();
    for _ in 0..200 {
        for r in 0..m {
            let mut acc = 0f32;
            for c in 0..m {
                acc += a[r * m + c] * x[c];
            }
            y[r] = acc;
        }
    }
    std::hint::black_box(&y);
    let secs = t.elapsed().as_secs_f64().max(1e-9);
    let gflops = (200.0 * 2.0 * (m * m) as f64) / secs / 1e9;
    (gbps, gflops)
}

// ---------------------------------------------------------------- node
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct NodeCapabilities {
    pub ram_bytes: u64,
    pub vram_bytes: u64,
    /// Virtual "RAM Boost"/zRAM-extended bytes reported by phones; NEVER
    /// counted as usable (swap-backed, destroys token latency).
    pub ram_boost_bytes: u64,
    pub swap_bytes: u64,
    /// Conservative OS/app planning reserve for exact profiles.
    /// 0 = default formula (max(ram/8, 256 MiB)).
    #[serde(default)]
    pub reserve_bytes: u64,
    pub mem_bandwidth_gbps: f64,
    pub link_gbps: f64,
    /// Dense compute score (GFLOPS-ish from probe benchmark).
    pub bench_score: f64,
    pub isa: IsaFeatures,
    pub arch: String,
    pub os: String,
    pub cores: u32,
}
impl NodeCapabilities {
    /// Usable RAM after OS/app reserve; swap + RAM-Boost excluded by design.
    pub fn usable_ram(&self) -> u64 {
        let reserve = if self.reserve_bytes > 0 {
            self.reserve_bytes
        } else {
            (self.ram_bytes / 8).max(256 * 1024 * 1024)
        };
        self.ram_bytes.saturating_sub(reserve)
    }
    pub fn usable_vram(&self) -> u64 {
        self.vram_bytes.saturating_sub(self.vram_bytes / 16)
    }
    pub fn total_usable(&self) -> u64 {
        self.usable_ram().saturating_add(self.usable_vram())
    }
    /// No-swap / RAM-Boost guard verdict.
    pub fn swap_guard(&self) -> SwapGuard {
        if self.ram_boost_bytes > 0 {
            SwapGuard::RamBoostExcluded(self.ram_boost_bytes)
        } else if self.swap_bytes > self.ram_bytes / 2 && self.swap_bytes > 0 {
            SwapGuard::SwapHeavy(self.swap_bytes)
        } else {
            SwapGuard::Ok
        }
    }
    /// Allocation weight: RAM capacity × bandwidth × benchmark × ISA.
    pub fn weight(&self) -> f64 {
        let ram_gb = self.total_usable() as f64 / GB as f64;
        // NaN/inf probe values must never poison sorting (panic) or plans.
        let bw = if self.mem_bandwidth_gbps.is_finite() { self.mem_bandwidth_gbps.clamp(0.5, 10_000.0) } else { 0.5 }.sqrt();
        let bench = if self.bench_score.is_finite() { self.bench_score.clamp(0.05, 1_000_000.0) } else { 0.05 }.sqrt();
        let w = ram_gb * bw * bench * self.isa.relative_speed();
        if w.is_finite() { w } else { 0.0 }
    }
    pub fn is_weak(&self) -> bool {
        self.total_usable() < 3 * GB || self.bench_score < 1.0
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum SwapGuard {
    Ok,
    /// Phone virtual RAM present; excluded from usable pool.
    RamBoostExcluded(u64),
    /// Swap > 50% RAM; node may thrash, allocate conservatively.
    SwapHeavy(u64),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClusterNode {
    pub id: String,
    pub name: String,
    pub transport: Transport,
    pub endpoint: String,
    pub caps: NodeCapabilities,
    pub profile: String,
    pub last_seen_unix: u64,
    pub healthy: bool,
}
impl ClusterNode {
    pub fn simulated(id: &str, profile: &DeviceProfile) -> Self {
        let mut caps = profile.caps.clone();
        if !caps.link_gbps.is_finite() || caps.link_gbps <= 0.0 {
            caps.link_gbps = profile.preferred_transport.typical_gbps();
        }
        ClusterNode {
            id: id.into(),
            name: profile.display_name.into(),
            transport: profile.preferred_transport,
            endpoint: format!("sim://{id}"),
            caps,
            profile: profile.id.into(),
            last_seen_unix: now_unix(),
            healthy: true,
        }
    }
}

pub fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

// ---------------------------------------------------------------- profiles
/// Placement role a profile is steered to by the allocator.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum ProfileRole {
    /// Strongest node: dense + hot experts first.
    Anchor,
    /// Ordinary shard holder (also the generic/unknown default).
    General,
    /// Weak node: Pseudo-AI/router/embedding specialist; dense/hot
    /// shards only when no stronger node exists.
    WeakSpecialist,
    /// Large-RAM slow-CPU node: cold-expert vault; total dense bytes
    /// capped (`dense_cap_bytes`) when a stronger node exists.
    MoeVault,
}
impl ProfileRole {
    pub fn name(self) -> &'static str {
        match self {
            ProfileRole::Anchor => "anchor",
            ProfileRole::General => "general",
            ProfileRole::WeakSpecialist => "weak-specialist",
            ProfileRole::MoeVault => "moe-vault",
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct DeviceProfile {
    pub id: &'static str,
    pub display_name: &'static str,
    /// Exact SoC/CPU (+ board codename where that is the identity).
    pub soc: &'static str,
    pub gpu: &'static str,
    /// USB port data ceiling in Gbps (0 = not recorded / no USB link).
    /// This is the port ceiling, NOT the usable cluster link:
    /// `caps.link_gbps` is the usable rate on the preferred transport.
    pub usb_gbps: f64,
    pub role: ProfileRole,
    /// Hard cap on total Dense shard bytes for MoeVault profiles
    /// (0 = uncapped). Enforced only when a non-vault strong node
    /// exists, so a lone vault can still host a whole model.
    pub dense_cap_bytes: u64,
    /// Comma-separated model/board signature tokens for auto-classify.
    pub signatures: &'static str,
    /// Comma-separated SoC/CPU signature tokens (caps-guarded).
    pub soc_signatures: &'static str,
    pub caps: NodeCapabilities,
    pub preferred_transport: Transport,
    pub notes: &'static str,
}

/// Set usable link rate + planning reserve on profile caps.
fn with_link_reserve(mut c: NodeCapabilities, link_gbps: f64, reserve_gb: f64) -> NodeCapabilities {
    c.link_gbps = link_gbps;
    c.reserve_bytes = (reserve_gb * GB as f64) as u64;
    c
}

fn caps(
    ram_gb: f64,
    vram_gb: f64,
    bw: f64,
    bench: f64,
    isa: IsaFeatures,
    arch: &str,
    os: &str,
    cores: u32,
) -> NodeCapabilities {
    NodeCapabilities {
        ram_bytes: (ram_gb * GB as f64) as u64,
        vram_bytes: (vram_gb * GB as f64) as u64,
        ram_boost_bytes: 0,
        swap_bytes: 0,
        reserve_bytes: 0,
        mem_bandwidth_gbps: bw,
        link_gbps: 0.0,
        bench_score: bench,
        isa,
        arch: arch.into(),
        os: os.into(),
        cores,
    }
}

/// Stanley's fleet + generic classes. Unknown devices never need a profile:
/// `generic_profile` builds one from probe data alone (universal support).
pub fn fleet_profiles() -> Vec<DeviceProfile> {
    vec![
        DeviceProfile {
            id: "hp-stream-n4000",
            display_name: "HP Stream (Celeron N4000, 4 GB)",
            soc: "Intel Celeron N4000 (2C/2T, Gemini Lake)",
            gpu: "Intel UHD Graphics 600",
            usb_gbps: 0.0,
            role: ProfileRole::WeakSpecialist,
            dense_cap_bytes: 0,
            signatures: "hp stream",
            soc_signatures: "",
            // N4000: NO AVX — scalar/SSE kernel path only, staged binaries
            // must not require AVX. eMMC + microSD, wired ADB clustering.
            caps: caps(4.0, 0.0, 12.0, 0.6, IsaFeatures::default(), "x86_64", "linux", 2),
            preferred_transport: Transport::UsbNcm,
            notes: "No AVX; weak-node specialist (pseudo/router/embeddings). Never assign dense shards requiring AVX kernels.",
        },
        DeviceProfile {
            id: "i9-rtx3070",
            display_name: "Orion-training PC (9th-gen i9, RTX 3070 8 GB, 16 GB)",
            soc: "9th-gen Intel Core i9",
            gpu: "NVIDIA GeForce RTX 3070 8 GB",
            usb_gbps: 0.0,
            role: ProfileRole::Anchor,
            dense_cap_bytes: 0,
            signatures: "rtx 3070",
            soc_signatures: "",
            caps: caps(
                16.0,
                8.0,
                40.0,
                18.0,
                IsaFeatures { avx: true, avx2: true, fma: true, ..Default::default() },
                "x86_64",
                "windows",
                8,
            ),
            preferred_transport: Transport::LanTcp,
            notes: "Pool anchor: dense/hot-expert shards in VRAM first, then RAM.",
        },
        DeviceProfile {
            id: "i3-avx1",
            display_name: "i3-class (AVX1 only)",
            soc: "Intel Core i3-class (AVX1 only)",
            gpu: "integrated",
            usb_gbps: 0.0,
            role: ProfileRole::General,
            dense_cap_bytes: 0,
            signatures: "",
            soc_signatures: "",
            caps: caps(
                8.0,
                0.0,
                20.0,
                3.0,
                IsaFeatures { avx: true, ..Default::default() },
                "x86_64",
                "linux",
                4,
            ),
            preferred_transport: Transport::LanTcp,
            notes: "AVX1 without AVX2/FMA: use avx1 kernel path, avoid int8 AVX2 kernels.",
        },
        DeviceProfile {
            id: "lenovo-duet5",
            display_name: "Lenovo Duet 5 (8 GB/128 GB, ChromeOS)",
            soc: "Qualcomm Snapdragon 7c Gen 2 (SC7180)",
            gpu: "Adreno 618",
            usb_gbps: 0.0,
            role: ProfileRole::General,
            dense_cap_bytes: 0,
            signatures: "duet 5",
            soc_signatures: "sc7180,snapdragon 7c",
            caps: caps(
                8.0,
                0.0,
                17.0,
                2.5,
                IsaFeatures { neon: true, sdot: true, ..Default::default() },
                "aarch64",
                "chromeos",
                8,
            ),
            preferred_transport: Transport::Mdns,
            notes: "NEON+SDOT int8 path; good mid-tier shard holder.",
        },
        DeviceProfile {
            id: "pixel-7-pro",
            display_name: "Pixel 7 Pro (12 GB)",
            soc: "Google Tensor G2",
            gpu: "Mali-G710 MP7",
            usb_gbps: 0.0,
            role: ProfileRole::General,
            dense_cap_bytes: 0,
            signatures: "pixel 7 pro",
            soc_signatures: "tensor g2",
            caps: {
                let mut c = caps(
                    12.0,
                    0.0,
                    30.0,
                    4.0,
                    IsaFeatures { neon: true, sdot: true, ..Default::default() },
                    "aarch64",
                    "android",
                    8,
                );
                c.ram_boost_bytes = 0; // Pixel: no RAM-Boost marketing RAM
                c
            },
            preferred_transport: Transport::AdbForward,
            notes: "Wired ADB zero-install node; thermal throttle — bench re-probe on hot-swap.",
        },
        DeviceProfile {
            id: "moto-g-stylus-2025",
            display_name: "Motorola moto g stylus 5G 2025",
            soc: "Qualcomm Snapdragon 6 Gen 3",
            gpu: "Adreno",
            usb_gbps: 0.0,
            role: ProfileRole::General,
            dense_cap_bytes: 0,
            signatures: "moto g stylus",
            soc_signatures: "snapdragon 6 gen 3",
            caps: {
                let mut c = caps(
                    8.0,
                    0.0,
                    18.0,
                    2.0,
                    IsaFeatures { neon: true, sdot: true, ..Default::default() },
                    "aarch64",
                    "android",
                    8,
                );
                // Motorola RAM Boost virtual RAM: excluded by swap guard.
                c.ram_boost_bytes = 8 * GB;
                c.swap_bytes = 8 * GB;
                c
            },
            preferred_transport: Transport::AdbForward,
            notes: "RAM Boost virtual RAM excluded from pool; physical 8 GB only.",
        },
        // ---- exact hardware profiles (Stanley's named devices) ----
        DeviceProfile {
            id: "lenovo-phaser360-n4000",
            display_name: "Lenovo Phaser 360 Chromebook (Celeron N4000, 4 GB)",
            soc: "Intel Celeron N4000 (2C/2T, 1.1-2.6 GHz, Gemini Lake), board phaser360 / C340-11",
            gpu: "Intel UHD Graphics 600",
            // 2x USB-C + 2x USB-A, all USB 3.1 Gen 1 (5 Gbps ceiling);
            // ChromeOS gadget/NCM is not assumed, so the usable cluster
            // link is Wi-Fi 802.11ac 2x2 via mDNS (~0.4 Gbps real).
            usb_gbps: 5.0,
            role: ProfileRole::WeakSpecialist,
            dense_cap_bytes: 0,
            signatures: "phaser360,chromebook c340,c340-11",
            soc_signatures: "celeron n4000",
            // N4000: NO AVX (SSE4.2 only) -> scalar kernel path.
            // 4 GB LPDDR4, 1.0 GB ChromeOS reserve -> 3.0 GB usable.
            caps: with_link_reserve(
                caps(4.0, 0.0, 9.0, 0.55, IsaFeatures::default(), "x86_64", "chromeos", 2),
                0.40, 1.0,
            ),
            preferred_transport: Transport::Mdns,
            notes: "No AVX; weak specialist (pseudo/router/embeddings). USB 3.1 Gen 1 ports, but cluster link is Wi-Fi ac mDNS unless USB gadget mode is proven on-device.",
        },
        DeviceProfile {
            id: "oneplus-nord-n200-de2118",
            display_name: "OnePlus Nord N200 DE2118 (Snapdragon 480, 4 GB)",
            soc: "Qualcomm Snapdragon 480 (SM4350, 2x Cortex-A76 + 6x Cortex-A55)",
            gpu: "Adreno 619",
            // Device port is USB-C 2.0 (480 Mbps ceiling) even though
            // the SoC could do more; wired ADB usable ~0.30 Gbps.
            usb_gbps: 0.48,
            role: ProfileRole::WeakSpecialist,
            dense_cap_bytes: 0,
            signatures: "de2118,nord n200",
            soc_signatures: "snapdragon 480,sm4350",
            // A76/A55: NEON + SDOT int8 path. 4 GB LPDDR4X,
            // 1.25 GB Android reserve -> 2.75 GB usable.
            caps: with_link_reserve(
                caps(4.0, 0.0, 11.0, 1.35, IsaFeatures { neon: true, sdot: true, ..Default::default() }, "aarch64", "android", 8),
                0.30, 1.25,
            ),
            preferred_transport: Transport::AdbForward,
            notes: "NEON+SDOT int8 is its strength; small RAM + USB 2.0 link make it a weak specialist / small cold-expert holder, not a dense host.",
        },
        DeviceProfile {
            id: "samsung-tab-a7-lite",
            display_name: "Samsung Galaxy Tab A7 Lite (Helio P22T, 3/4 GB)",
            soc: "MediaTek Helio P22T (MT8768T, 8x Cortex-A53)",
            gpu: "PowerVR GE8320",
            usb_gbps: 0.48, // USB-C 2.0; wired ADB usable ~0.30 Gbps
            role: ProfileRole::WeakSpecialist,
            dense_cap_bytes: 0,
            signatures: "sm-t220,sm-t225,tab a7 lite",
            soc_signatures: "helio p22t,mt8768t",
            // Cortex-A53 (ARMv8.0): NEON yes, SDOT NO. Conservative
            // 3 GB variant default (1.0 GB reserve -> 2.0 GB usable);
            // the 4 GB variant is applied from probe RAM by
            // profile_from_probe (1.25 GB reserve -> 2.75 GB usable).
            caps: with_link_reserve(
                caps(3.0, 0.0, 5.5, 0.65, IsaFeatures { neon: true, ..Default::default() }, "aarch64", "android", 8),
                0.30, 1.0,
            ),
            preferred_transport: Transport::AdbForward,
            notes: "A53: NEON only, no SDOT int8 path. Weak specialist. 3 GB floor until probe proves the 4 GB variant; RAM-Plus virtual RAM never counted.",
        },
        DeviceProfile {
            id: "honor-p20-lite-ane-lx3",
            display_name: "Honor P20 Lite ANE-LX3 (Kirin 659, 4 GB)",
            soc: "HiSilicon Kirin 659 (8x Cortex-A53)",
            gpu: "Mali-T830 MP2",
            usb_gbps: 0.48, // USB-C 2.0; wired ADB usable ~0.30 Gbps
            role: ProfileRole::WeakSpecialist,
            dense_cap_bytes: 0,
            signatures: "ane-lx3,p20 lite",
            soc_signatures: "kirin 659,hi6250",
            // Cortex-A53: NEON yes, SDOT NO. 4 GB, 1.25 GB Android
            // reserve -> 2.75 GB usable. ANE-LX3 Wi-Fi is 802.11b/g/n
            // 2.4 GHz only (no ac on this variant): wired ADB or bust.
            caps: with_link_reserve(
                caps(4.0, 0.0, 7.0, 0.75, IsaFeatures { neon: true, ..Default::default() }, "aarch64", "android", 8),
                0.30, 1.25,
            ),
            preferred_transport: Transport::AdbForward,
            notes: "A53: NEON only, no SDOT. Weak specialist. ANE-LX3 has 2.4 GHz-only Wi-Fi, so wired ADB is the only sane cluster link.",
        },
        DeviceProfile {
            id: "dell-optiplex-3010-i3-3220",
            display_name: "Dell OptiPlex 3010 (Core i3-3220, 16 GB)",
            soc: "Intel Core i3-3220 (2C/4T, 3.3 GHz, Ivy Bridge)",
            gpu: "Intel HD Graphics 2500",
            // All USB ports are USB 2.0; the cluster link is the
            // onboard Gigabit Ethernet (~0.94 Gbps usable), not USB.
            usb_gbps: 0.48,
            role: ProfileRole::MoeVault,
            dense_cap_bytes: 2 * GB,
            signatures: "optiplex 3010,optiplex3010",
            soc_signatures: "i3-3220",
            // Ivy Bridge: AVX1 yes, AVX2/FMA NO -> avx1 kernel path.
            // 16 GB as installed (above Dell's rated 8 GB max for this
            // chassis: probe RAM always wins, see profile_from_probe),
            // 2.0 GB reserve -> 14.0 GB usable. DDR3-1600 dual channel.
            caps: with_link_reserve(
                caps(16.0, 0.0, 17.0, 2.2, IsaFeatures { avx: true, ..Default::default() }, "x86_64", "unknown", 4),
                0.94, 2.0,
            ),
            preferred_transport: Transport::LanTcp,
            notes: "MoE vault: big RAM, slow AVX1 CPU. Cold experts live here; dense capped at 2 GB total when a stronger node exists. GbE link, USB 2.0 only.",
        },
    ]
}

pub fn profile_by_id(id: &str) -> Option<DeviceProfile> {
    fleet_profiles().into_iter().find(|p| p.id == id)
}

/// Universal fallback: any unknown device becomes a node from probe data.
pub fn generic_profile(caps_in: NodeCapabilities) -> DeviceProfile {
    // Leak-free static-ish profile: id/name are &'static, use generic labels.
    DeviceProfile {
        id: "generic-unknown",
        display_name: "Generic device (probed)",
        soc: "unknown (probed)",
        gpu: "unknown (probed)",
        usb_gbps: 0.0,
        role: ProfileRole::General,
        dense_cap_bytes: 0,
        signatures: "",
        soc_signatures: "",
        caps: caps_in,
        preferred_transport: Transport::Mdns,
        notes: "Unknown device: capabilities from probe only, conservative allocation.",
    }
}

/// Identity strings a device can report about itself (Android
/// ro.product.model / ro.board.platform, ChromeOS board name, DMI
/// product name, /proc/cpuinfo model name, ...). Any field may be "".
#[derive(Clone, Copy, Debug, Default)]
pub struct DeviceSignature<'a> {
    pub model: &'a str,
    pub board: &'a str,
    pub soc: &'a str,
    pub cpu: &'a str,
}

fn norm_sig(text: &str) -> String {
    text.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect()
}
fn sig_hit(haystack_norm: &str, tokens_csv: &str) -> bool {
    tokens_csv.split(',').map(norm_sig).any(|t| !t.is_empty() && haystack_norm.contains(&t))
}
/// SoC-token matches need a caps guard: the same SoC ships in other
/// devices, and the same CPU (N4000) is in two fleet machines.
fn soc_guard(id: &str, c: &NodeCapabilities) -> bool {
    match id {
        // Phaser vs HP Stream: identical N4000, ChromeOS decides.
        "lenovo-phaser360-n4000" => c.os == "chromeos",
        "oneplus-nord-n200-de2118" => c.os == "android" && c.isa.sdot && c.ram_bytes <= 9 * GB / 2,
        "samsung-tab-a7-lite" | "honor-p20-lite-ane-lx3" => {
            c.os == "android" && c.isa.neon && !c.isa.sdot && c.ram_bytes <= 9 * GB / 2
        }
        "dell-optiplex-3010-i3-3220" => c.isa.avx && !c.isa.avx2 && !c.isa.fma,
        _ => true,
    }
}

/// Auto-classify by reported identity first (model/board tokens are
/// exact), then guarded SoC/CPU tokens, then caps-only heuristics.
pub fn classify_signature(sig: &DeviceSignature, c: &NodeCapabilities) -> &'static str {
    let fleet = fleet_profiles();
    let model_board = norm_sig(&format!("{} {}", sig.model, sig.board));
    if !model_board.is_empty() {
        for p in &fleet {
            if sig_hit(&model_board, p.signatures) {
                return p.id;
            }
        }
    }
    let soc_cpu = norm_sig(&format!("{} {}", sig.soc, sig.cpu));
    if !soc_cpu.is_empty() {
        for p in &fleet {
            if sig_hit(&soc_cpu, p.soc_signatures) && soc_guard(p.id, c) {
                return p.id;
            }
        }
    }
    classify(c)
}

/// Instantiate the classified profile with probe truth applied:
/// probed RAM replaces the template (Tab A7 Lite 3 vs 4 GB variant,
/// OptiPlex probed at Dell's rated 8 GB is never inflated to 16),
/// probed ISA is intersected with the profile ISA (a kernel path the
/// probe does not confirm is never selected), measured link wins.
pub fn profile_from_probe(sig: &DeviceSignature, probed: &NodeCapabilities) -> DeviceProfile {
    let id = classify_signature(sig, probed);
    if id == "generic-unknown" {
        return generic_profile(probed.clone());
    }
    let mut p = profile_by_id(id).unwrap_or_else(|| generic_profile(probed.clone()));
    if probed.ram_bytes > 0 {
        p.caps.ram_bytes = probed.ram_bytes;
        if p.id == "samsung-tab-a7-lite" {
            // 4 GB variant carries a larger Android reserve.
            p.caps.reserve_bytes = if probed.ram_bytes >= 7 * GB / 2 { 5 * GB / 4 } else { GB };
        }
    }
    if probed.arch == p.caps.arch {
        let (a, b) = (p.caps.isa, probed.isa);
        p.caps.isa = IsaFeatures {
            avx: a.avx && b.avx,
            avx2: a.avx2 && b.avx2,
            avx512: a.avx512 && b.avx512,
            fma: a.fma && b.fma,
            neon: a.neon && b.neon,
            sdot: a.sdot && b.sdot,
            sve: a.sve && b.sve,
        };
    }
    if probed.link_gbps.is_finite() && probed.link_gbps > 0.0 {
        p.caps.link_gbps = probed.link_gbps;
    }
    if probed.ram_boost_bytes > 0 {
        p.caps.ram_boost_bytes = probed.ram_boost_bytes;
    }
    p
}

/// Match a probed device to a fleet profile by arch/RAM/ISA signature,
/// else generic. Caps alone cannot separate the two A53/4 GB Android
/// devices (Tab A7 Lite 4 GB vs P20 Lite) — those need a model/SoC
/// string via `classify_signature`, so caps-only stays generic there
/// rather than guessing an exact identity.
pub fn classify(c: &NodeCapabilities) -> &'static str {
    if c.vram_bytes >= 7 * GB {
        "i9-rtx3070"
    } else if c.arch == "x86_64" && !c.isa.avx && c.ram_bytes <= 5 * GB {
        // N4000-class: ChromeOS board = Phaser 360, else HP Stream.
        if c.os == "chromeos" { "lenovo-phaser360-n4000" } else { "hp-stream-n4000" }
    } else if c.arch == "x86_64" && c.isa.avx && !c.isa.avx2 {
        // AVX1 desktop: 16 GB unit is the OptiPlex vault, smaller
        // AVX1 boxes stay the generic i3 class.
        if c.ram_bytes >= 12 * GB { "dell-optiplex-3010-i3-3220" } else { "i3-avx1" }
    } else if c.arch == "aarch64" && c.os == "chromeos" && c.isa.sdot {
        "lenovo-duet5"
    } else if c.arch == "aarch64" && c.os == "android" && c.isa.sdot && c.ram_bytes >= 11 * GB {
        "pixel-7-pro"
    } else if c.ram_boost_bytes > 0 && c.arch == "aarch64" && c.os == "android" && c.ram_bytes <= 10 * GB {
        "moto-g-stylus-2025"
    } else if c.arch == "aarch64" && c.os == "android" && c.isa.sdot
        && c.ram_bytes >= 7 * GB / 2 && c.ram_bytes <= 9 * GB / 2 {
        // 4 GB SDOT Android heuristic (Nord N200 class quirks).
        "oneplus-nord-n200-de2118"
    } else if c.arch == "aarch64" && c.os == "android" && c.isa.neon && !c.isa.sdot
        && c.ram_bytes > 0 && c.ram_bytes <= 7 * GB / 2 {
        // 3 GB A53 Android: Tab A7 Lite floor variant (P20 Lite is 4 GB).
        "samsung-tab-a7-lite"
    } else {
        "generic-unknown"
    }
}

// ---------------------------------------------------------------- registry
#[derive(Default)]
pub struct NodeRegistry {
    nodes: BTreeMap<String, ClusterNode>,
}
impl NodeRegistry {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn upsert(&mut self, mut node: ClusterNode) {
        if node.id.trim().is_empty() { return; }
        if !node.caps.link_gbps.is_finite() || node.caps.link_gbps <= 0.0 {
            node.caps.link_gbps = node.transport.typical_gbps();
        }
        node.last_seen_unix = now_unix();
        self.nodes.insert(node.id.clone(), node);
    }
    pub fn heartbeat(&mut self, id: &str) -> bool {
        if let Some(n) = self.nodes.get_mut(id) {
            n.last_seen_unix = now_unix();
            n.healthy = true;
            true
        } else {
            false
        }
    }
    pub fn remove(&mut self, id: &str) -> Option<ClusterNode> {
        self.nodes.remove(id)
    }
    /// Expire nodes not seen within `ttl`; returns expired ids (hot-swap trigger).
    pub fn expire(&mut self, ttl: Duration) -> Vec<String> {
        let cutoff = now_unix().saturating_sub(ttl.as_secs());
        let dead: Vec<String> = self
            .nodes
            .values()
            .filter(|n| n.last_seen_unix < cutoff)
            .map(|n| n.id.clone())
            .collect();
        for id in &dead {
            self.nodes.remove(id);
        }
        dead
    }
    pub fn nodes(&self) -> Vec<&ClusterNode> {
        self.nodes.values().filter(|n| n.healthy).collect()
    }
    pub fn pool_usable_bytes(&self) -> u64 {
        self.nodes().iter().fold(0u64, |a, n| a.saturating_add(n.caps.total_usable()))
    }
    pub fn len(&self) -> usize {
        self.nodes.len()
    }
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }
}

/// Parse `adb devices` output into discovery candidates (serial, state).
pub fn parse_adb_devices(text: &str) -> Vec<(String, String)> {
    text.lines()
        .filter_map(|l| {
            let mut it = l.split_whitespace();
            let serial = it.next()?;
            let state = it.next()?;
            if serial == "List" || state == "of" {
                return None;
            }
            Some((serial.to_string(), state.to_string()))
        })
        .filter(|(_, s)| s == "device")
        .collect()
}

/// Parse an mDNS TXT-ish announcement `id=..;host=..;port=..;ram_gb=..`.
pub fn parse_mdns_announce(text: &str) -> Option<(String, String, u16)> {
    let mut id = None;
    let mut host = None;
    let mut port = None;
    for part in text.split(';') {
        let Some((k, v)) = part.split_once('=') else { continue };
        let v = v.trim();
        if v.is_empty() { continue; }
        match k.trim() {
            "id" => id = Some(v.to_string()),
            "host" => host = Some(v.to_string()),
            "port" => port = v.parse::<u16>().ok().filter(|&p| p > 0),
            _ => {}
        }
    }
    Some((id?, host?, port?))
}

// ---------------------------------------------------------------- tier/KV
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum PoolTier {
    /// Pseudo-AI only.
    Pseudo,
    /// Small seed/GGUF (<=4B Q4).
    Small,
    /// Mid (<=14B Q4).
    Mid,
    /// Large (<=35B flagship entropy-4bit).
    Large,
    /// XL pool: multiple flagships / 70B-class Q4.
    Xl,
}
impl PoolTier {
    pub fn name(self) -> &'static str {
        match self {
            PoolTier::Pseudo => "pseudo",
            PoolTier::Small => "small",
            PoolTier::Mid => "mid",
            PoolTier::Large => "large",
            PoolTier::Xl => "xl",
        }
    }
}
pub fn tier_for_pool(pool_usable: u64) -> PoolTier {
    match pool_usable {
        0..=2_000_000_000 => PoolTier::Pseudo,
        2_000_000_001..=6_000_000_000 => PoolTier::Small,
        6_000_000_001..=16_000_000_000 => PoolTier::Mid,
        16_000_000_001..=36_000_000_000 => PoolTier::Large,
        _ => PoolTier::Xl,
    }
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
pub struct KvConfig {
    /// Bits per KV element; Q4 default (4), Q8/FP16 only when pool is roomy.
    pub kv_bits: u32,
    pub context_tokens: u32,
    pub kv_bytes: u64,
}
/// Q4 KV by default; context scales with pool headroom after weights.
pub fn kv_default(pool_usable: u64, weight_bytes: u64, layers: u32, kv_dim: u32) -> KvConfig {
    let headroom = pool_usable.saturating_sub(weight_bytes);
    let kv_bits = if headroom > 48 * GB { 8 } else { 4 };
    // bytes/token = layers * kv_dim * 2 (K+V) * bits/8
    let per_token = (layers as u64).saturating_mul(kv_dim as u64).saturating_mul(2).saturating_mul(kv_bits as u64).checked_div(8).unwrap_or(u64::MAX).max(1);
    let budget = headroom / 2; // half headroom for KV, half for activations/cache
    let ctx = (budget / per_token).clamp(512, 131_072) as u32;
    // round down to power-of-two-ish step
    let ctx = [131072, 65536, 32768, 16384, 8192, 4096, 2048, 1024, 512]
        .into_iter()
        .find(|&c| c <= ctx)
        .unwrap_or(512);
    KvConfig {
        kv_bits,
        context_tokens: ctx,
        kv_bytes: per_token.saturating_mul(ctx as u64),
    }
}

// ---------------------------------------------------------------- allocator
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Shard {
    pub name: String,
    pub bytes: u64,
    pub kind: ShardKind,
    /// MoE expert hotness 0..1 (routing frequency); 0 for dense.
    pub hotness: f64,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum ShardKind {
    Dense,
    MoeExpert,
    Embedding,
    Router,
    PseudoSpecialist,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Assignment {
    pub shard: String,
    pub node_id: String,
    pub bytes: u64,
    pub role: NodeRole,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum NodeRole {
    DenseHost,
    HotExpertHost,
    ColdExpertHost,
    /// Weak nodes: pseudo-AI, routing, embeddings, symbolic specialists.
    WeakSpecialist,
    Coordinator,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SplitPlan {
    pub assignments: Vec<Assignment>,
    pub per_node_bytes: BTreeMap<String, u64>,
    pub tier: PoolTier,
    pub kv: KvConfig,
    pub warnings: Vec<String>,
}

/// Tensor-split allocator: weighted by RAM+bandwidth+benchmark+ISA,
/// capacity-capped per node, MoE-aware (hot experts → strongest nodes,
/// cold experts spread), weak nodes get specialist roles not dense shards.
pub fn allocate(
    nodes: &[&ClusterNode],
    shards: &[Shard],
    layers: u32,
    kv_dim: u32,
) -> Result<SplitPlan, String> {
    if nodes.is_empty() {
        return Err("no nodes in pool".into());
    }
    if nodes.len() > 1024 || shards.len() > 4096 {
        return Err("pool/shard count exceeds supported bound".into());
    }
    {
        let mut ids = std::collections::BTreeSet::new();
        for n in nodes {
            if n.id.trim().is_empty() || !ids.insert(n.id.as_str()) {
                return Err(format!("duplicate or empty node id {:?}", n.id));
            }
        }
        let mut names = std::collections::BTreeSet::new();
        for sh in shards {
            if sh.name.trim().is_empty() || !names.insert(sh.name.as_str()) {
                return Err(format!("duplicate or empty shard name {:?}", sh.name));
            }
        }
    }
    let total_shard: u64 = shards.iter().try_fold(0u64, |a, s| a.checked_add(s.bytes)).ok_or("shard byte total overflow")?;
    let pool: u64 = nodes.iter().fold(0u64, |a, n| a.saturating_add(n.caps.total_usable()));
    if total_shard > pool {
        return Err(format!(
            "model {total_shard} B exceeds pool usable {pool} B (swap/RAM-Boost excluded)"
        ));
    }
    let mut warnings = Vec::new();
    for n in nodes {
        match n.caps.swap_guard() {
            SwapGuard::RamBoostExcluded(b) => warnings.push(format!(
                "{}: {} GB RAM-Boost virtual RAM excluded from pool",
                n.name,
                b / GB
            )),
            SwapGuard::SwapHeavy(b) => warnings.push(format!(
                "{}: swap {} GB > 50% RAM, allocate conservatively",
                n.name,
                b / GB
            )),
            SwapGuard::Ok => {}
        }
        if n.caps.kernel_path_is_scalar() {
            warnings.push(format!(
                "{}: scalar kernel path (no AVX/NEON), specialist role preferred",
                n.name
            ));
        }
        if let Some(p) = profile_by_id(&n.profile) {
            if p.role == ProfileRole::MoeVault && p.dense_cap_bytes > 0 {
                warnings.push(format!(
                    "{}: MoE vault, dense capped at {} GB (cold experts preferred)",
                    n.name,
                    p.dense_cap_bytes / GB
                ));
            }
        }
    }
    // Sort nodes strongest first; shards largest/hottest first.
    let mut ranked: Vec<&ClusterNode> = nodes.to_vec();
    ranked.sort_by(|a, b| b.caps.weight().total_cmp(&a.caps.weight()).then_with(|| a.id.cmp(&b.id)));
    let mut remaining: BTreeMap<String, u64> = ranked
        .iter()
        .map(|n| (n.id.clone(), n.caps.total_usable()))
        .collect();
    let mut ordered: Vec<&Shard> = shards.iter().collect();
    ordered.sort_by(|a, b| {
        let hot = |h: f64| if h.is_finite() { h.clamp(0.0, 1.0) } else { 0.0 };
        let ka = a.bytes as f64 * (1.0 + hot(a.hotness));
        let kb = b.bytes as f64 * (1.0 + hot(b.hotness));
        kb.total_cmp(&ka).then_with(|| a.name.cmp(&b.name))
    });
    let mut assignments = Vec::new();
    let mut per_node: BTreeMap<String, u64> = BTreeMap::new();
    // Profile placement policy per node (generic/unknown = General, uncapped).
    let policies: BTreeMap<String, (ProfileRole, u64)> = ranked
        .iter()
        .map(|n| {
            let pol = profile_by_id(&n.profile)
                .map(|p| (p.role, p.dense_cap_bytes))
                .unwrap_or((ProfileRole::General, 0));
            (n.id.clone(), pol)
        })
        .collect();
    let role_of = |n: &ClusterNode| policies.get(&n.id).map(|p| p.0).unwrap_or(ProfileRole::General);
    // A "strong" alternative exists: dense/hot must avoid weak nodes and
    // the vault dense cap binds. Without one, every node may host dense
    // (single-device pools keep working).
    let strong_exists = ranked.iter().any(|n| !n.caps.is_weak() && role_of(n) != ProfileRole::WeakSpecialist);
    let cap_binds = ranked.iter().any(|n| {
        !n.caps.is_weak() && !matches!(role_of(n), ProfileRole::WeakSpecialist | ProfileRole::MoeVault)
    });
    let mut dense_used: BTreeMap<String, u64> = BTreeMap::new();
    // Depth-first placement in greedy candidate order with backtracking:
    // pure greedy falsely rejects feasible bin-packings (fragmentation).
    // Visit budget bounds worst-case exponential blowup on huge inputs.
    fn place(
        idx: usize,
        ordered: &[&Shard],
        ranked: &[&ClusterNode],
        remaining: &mut BTreeMap<String, u64>,
        assignments: &mut Vec<Assignment>,
        per_node: &mut BTreeMap<String, u64>,
        policies: &BTreeMap<String, (ProfileRole, u64)>,
        dense_used: &mut BTreeMap<String, u64>,
        strong_exists: bool,
        cap_binds: bool,
        budget: &mut u64,
    ) -> bool {
        if idx == ordered.len() { return true; }
        if *budget == 0 { return false; }
        *budget -= 1;
        let shard = ordered[idx];
        let role_of = |n: &ClusterNode| policies.get(&n.id).map(|p| p.0).unwrap_or(ProfileRole::General);
        let dense_like = matches!(shard.kind, ShardKind::Dense)
            || (shard.kind == ShardKind::MoeExpert && shard.hotness >= 0.3);
        // Candidate preference groups by shard kind + profile role;
        // backtracking still explores every node, order is preference.
        let group = |n: &ClusterNode| -> u8 {
            let weak = n.caps.is_weak() || role_of(n) == ProfileRole::WeakSpecialist;
            match shard.kind {
                ShardKind::Dense => match role_of(n) {
                    _ if weak => 3,
                    ProfileRole::Anchor => 0,
                    ProfileRole::MoeVault => 2,
                    _ => 1,
                },
                ShardKind::MoeExpert if shard.hotness >= 0.3 => match role_of(n) {
                    _ if weak => 3,
                    ProfileRole::Anchor => 0,
                    ProfileRole::MoeVault => 2,
                    _ => 1,
                },
                // Cold experts: vault first (big RAM, rare wake), then
                // weak nodes, anchor last (preserve VRAM/hot capacity).
                ShardKind::MoeExpert => match role_of(n) {
                    ProfileRole::MoeVault => 0,
                    _ if weak => 1,
                    ProfileRole::Anchor => 3,
                    _ => 2,
                },
                // Pseudo/router/embedding specialists: weak nodes first.
                _ => match role_of(n) {
                    _ if weak => 0,
                    ProfileRole::Anchor => 3,
                    ProfileRole::MoeVault => 2,
                    _ => 1,
                },
            }
        };
        let mut order: Vec<usize> = (0..ranked.len()).collect();
        order.sort_by(|&a, &b| {
            group(ranked[a])
                .cmp(&group(ranked[b]))
                .then_with(|| ranked[b].caps.weight().total_cmp(&ranked[a].caps.weight()))
                .then_with(|| ranked[a].id.cmp(&ranked[b].id))
        });
        for ni in order {
            let node = ranked[ni];
            if dense_like
                && (node.caps.is_weak() || role_of(node) == ProfileRole::WeakSpecialist)
                && strong_exists { continue; }
            // MoE-vault dense cap (total dense bytes per vault node).
            if shard.kind == ShardKind::Dense && cap_binds {
                let cap = policies.get(&node.id).map(|p| p.1).unwrap_or(0);
                if cap > 0 && dense_used.get(&node.id).copied().unwrap_or(0).saturating_add(shard.bytes) > cap {
                    continue;
                }
            }
            let rem = remaining[&node.id];
            if rem < shard.bytes { continue; }
            remaining.insert(node.id.clone(), rem - shard.bytes);
            *per_node.entry(node.id.clone()).or_default() += shard.bytes;
            if shard.kind == ShardKind::Dense {
                *dense_used.entry(node.id.clone()).or_default() += shard.bytes;
            }
            let role = match shard.kind {
                ShardKind::Dense => NodeRole::DenseHost,
                ShardKind::MoeExpert if shard.hotness >= 0.3 => NodeRole::HotExpertHost,
                ShardKind::MoeExpert => NodeRole::ColdExpertHost,
                _ if node.caps.is_weak() || role_of(node) == ProfileRole::WeakSpecialist => NodeRole::WeakSpecialist,
                _ => NodeRole::Coordinator,
            };
            assignments.push(Assignment { shard: shard.name.clone(), node_id: node.id.clone(), bytes: shard.bytes, role });
            if place(idx + 1, ordered, ranked, remaining, assignments, per_node, policies, dense_used, strong_exists, cap_binds, budget) { return true; }
            assignments.pop();
            *per_node.get_mut(&node.id).unwrap() -= shard.bytes;
            if shard.kind == ShardKind::Dense {
                *dense_used.get_mut(&node.id).unwrap() -= shard.bytes;
            }
            remaining.insert(node.id.clone(), rem);
            if *budget == 0 { return false; }
        }
        false
    }
    let mut budget: u64 = 200_000;
    if !place(0, &ordered, &ranked, &mut remaining, &mut assignments, &mut per_node, &policies, &mut dense_used, strong_exists, cap_binds, &mut budget) {
        return Err("shards fit no placement (fragmentation/capacity/weak-node rules)".into());
    }
    per_node.retain(|_, v| *v > 0);
    Ok(SplitPlan {
        assignments,
        per_node_bytes: per_node,
        tier: tier_for_pool(pool),
        kv: kv_default(pool, total_shard, layers, kv_dim),
        warnings,
    })
}

impl NodeCapabilities {
    pub fn kernel_path_is_scalar(&self) -> bool {
        self.isa.kernel_path() == "scalar"
    }
}

/// Pre-cache plan: fetch order per node, hottest/largest first, with ETA
/// from link bandwidth so shards arrive before first token needs them.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PrecacheEntry {
    pub shard: String,
    pub node_id: String,
    pub bytes: u64,
    pub eta_secs: f64,
}
pub fn precache_plan(plan: &SplitPlan, nodes: &[&ClusterNode]) -> Vec<PrecacheEntry> {
    let mut out: Vec<PrecacheEntry> = plan
        .assignments
        .iter()
        .map(|a| {
            let link = nodes
                .iter()
                .find(|n| n.id == a.node_id)
                .map(|n| if n.caps.link_gbps.is_finite() { n.caps.link_gbps.clamp(0.01, 100_000.0) } else { 0.01 })
                .unwrap_or(0.1);
            PrecacheEntry {
                shard: a.shard.clone(),
                node_id: a.node_id.clone(),
                bytes: a.bytes,
                eta_secs: { let e = a.bytes as f64 * 8.0 / (link * 1e9); if e.is_finite() { e } else { f64::MAX } },
            }
        })
        .collect();
    out.sort_by(|a, b| b.bytes.cmp(&a.bytes));
    out
}

// ---------------------------------------------------------------- hot-swap
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct HotSwapDecision {
    pub apply: bool,
    pub reason: String,
    pub moved_shards: usize,
    pub moved_bytes: u64,
}

/// Hot-swap only at turn boundaries, with hysteresis: a re-plan must move
/// at least `min_gain` fraction better (or a node died) and respect cooldown,
/// otherwise keep the current placement (avoid thrash on flaky links).
pub fn hot_swap_decision(
    current: &SplitPlan,
    proposed: &SplitPlan,
    at_turn_boundary: bool,
    node_lost: bool,
    secs_since_last_swap: u64,
    cooldown_secs: u64,
) -> HotSwapDecision {
    let cur: BTreeMap<&str, &str> = current
        .assignments
        .iter()
        .map(|a| (a.shard.as_str(), a.node_id.as_str()))
        .collect();
    let mut moved = 0usize;
    let mut moved_bytes = 0u64;
    for a in &proposed.assignments {
        if cur.get(a.shard.as_str()) != Some(&a.node_id.as_str()) {
            moved += 1;
            moved_bytes = moved_bytes.saturating_add(a.bytes);
        }
    }
    if moved == 0 {
        return HotSwapDecision { apply: false, reason: "placement unchanged".into(), moved_shards: 0, moved_bytes: 0 };
    }
    if !at_turn_boundary && !node_lost {
        return HotSwapDecision {
            apply: false,
            reason: "deferred to turn boundary".into(),
            moved_shards: moved,
            moved_bytes,
        };
    }
    if secs_since_last_swap < cooldown_secs && !node_lost {
        return HotSwapDecision {
            apply: false,
            reason: format!("hysteresis cooldown {cooldown_secs}s"),
            moved_shards: moved,
            moved_bytes,
        };
    }
    HotSwapDecision {
        apply: true,
        reason: if node_lost { "node lost, re-place".into() } else { "turn-boundary swap".into() },
        moved_shards: moved,
        moved_bytes,
    }
}

/// Checkpoint: serialize plan + session state with checksum for resume
/// after hot-swap / node loss. Fail-closed on corruption.
pub fn checkpoint(plan: &SplitPlan, session_state: &[u8]) -> Vec<u8> {
    let Ok(plan_json) = serde_json::to_vec(plan) else { return Vec::new() };
    if plan_json.len() > u32::MAX as usize || session_state.len() > u32::MAX as usize {
        return Vec::new(); // unrepresentable; restore fails closed
    }
    let mut out = Vec::new();
    out.extend_from_slice(b"KEIMCLU1");
    out.extend_from_slice(&(plan_json.len() as u32).to_le_bytes());
    out.extend_from_slice(&plan_json);
    out.extend_from_slice(&(session_state.len() as u32).to_le_bytes());
    out.extend_from_slice(session_state);
    let sum: u32 = out.iter().fold(0u32, |a, &b| a.wrapping_add(b as u32).rotate_left(1));
    out.extend_from_slice(&sum.to_le_bytes());
    out
}
pub fn restore_checkpoint(bytes: &[u8]) -> Result<(SplitPlan, Vec<u8>), String> {
    if bytes.len() < 16 || &bytes[0..8] != b"KEIMCLU1" {
        return Err("bad checkpoint magic".into());
    }
    let (body, sum_bytes) = bytes.split_at(bytes.len() - 4);
    let expect = u32::from_le_bytes(sum_bytes.try_into().map_err(|_| "truncated")?);
    let actual: u32 = body.iter().fold(0u32, |a, &b| a.wrapping_add(b as u32).rotate_left(1));
    if expect != actual {
        return Err("checkpoint checksum mismatch".into());
    }
    let plan_len = u32::from_le_bytes(body[8..12].try_into().map_err(|_| "truncated")?) as usize;
    let plan_end = 12 + plan_len;
    if body.len() < plan_end + 4 {
        return Err("truncated checkpoint".into());
    }
    let plan: SplitPlan =
        serde_json::from_slice(&body[12..plan_end]).map_err(|e| e.to_string())?;
    let state_len =
        u32::from_le_bytes(body[plan_end..plan_end + 4].try_into().map_err(|_| "truncated")?)
            as usize;
    if body.len() != plan_end + 4 + state_len {
        return Err("checkpoint length mismatch (truncated or trailing bytes)".into());
    }
    Ok((plan, body[plan_end + 4..plan_end + 4 + state_len].to_vec()))
}

// ---------------------------------------------------------------- local node
/// Cached local probe: benchmark_local is far too expensive per GUI frame
/// or per API request.
pub fn local_node_cached() -> ClusterNode {
    static CACHE: std::sync::OnceLock<ClusterNode> = std::sync::OnceLock::new();
    CACHE.get_or_init(local_node).clone()
}

pub fn local_node() -> ClusterNode {
    let (bw, bench) = benchmark_local();
    let caps = NodeCapabilities {
        ram_bytes: probe_local_ram_bytes(),
        vram_bytes: 0,
        ram_boost_bytes: 0,
        swap_bytes: probe_local_swap_bytes(),
        reserve_bytes: 0,
        mem_bandwidth_gbps: bw,
        link_gbps: Transport::Local.typical_gbps(),
        bench_score: bench,
        isa: probe_local_isa(),
        arch: std::env::consts::ARCH.into(),
        os: std::env::consts::OS.into(),
        cores: std::thread::available_parallelism().map(|n| n.get() as u32).unwrap_or(1),
    };
    let profile = classify(&caps).to_string();
    ClusterNode {
        id: "local".into(),
        name: "This device".into(),
        transport: Transport::Local,
        endpoint: "local".into(),
        caps,
        profile,
        last_seen_unix: now_unix(),
        healthy: true,
    }
}

/// Simulated Stanley fleet pool (tests/GUI preview without hardware).
pub fn simulated_fleet() -> Vec<ClusterNode> {
    fleet_profiles()
        .iter()
        .enumerate()
        .map(|(i, p)| ClusterNode::simulated(&format!("fleet-{i}"), p))
        .collect()
}

pub fn cluster_panel(ui: &mut eframe::egui::Ui) {
    ui.heading("Cluster · general device pool");
    ui.label(
        "Any probed device can join (ADB forwarding / USB NCM / mDNS / WireGuard / LAN). \
         Tensor-split is weighted by RAM + bandwidth + benchmark + ISA; MoE hot experts go to \
         strong nodes, weak nodes run Pseudo-AI/router/embedding specialists. Swap and phone \
         RAM-Boost virtual RAM are excluded from the pool. Q4 KV by default.",
    );
    let fleet = simulated_fleet();
    let pool: u64 = fleet.iter().map(|n| n.caps.total_usable()).sum();
    ui.label(format!(
        "Fleet preview: {} nodes, {:.1} GB usable pool, tier {}",
        fleet.len(),
        pool as f64 / GB as f64,
        tier_for_pool(pool).name()
    ));
    for n in &fleet {
        let role = profile_by_id(&n.profile).map(|p| p.role.name()).unwrap_or("general");
        ui.label(format!(
            "• {} [{} via {}, {}] {:.1} GB usable, kernel {}, bench {:.1}, link {:.2} Gbps",
            n.name,
            n.profile,
            n.transport.name(),
            role,
            n.caps.total_usable() as f64 / GB as f64,
            n.caps.isa.kernel_path(),
            n.caps.bench_score,
            n.caps.link_gbps
        ));
    }
    let local = local_node_cached();
    ui.label(format!(
        "This device: {:.1} GB RAM, kernel {}, {:.1} GB/s, bench {:.2}",
        local.caps.ram_bytes as f64 / GB as f64,
        local.caps.isa.kernel_path(),
        local.caps.mem_bandwidth_gbps,
        local.caps.bench_score
    ));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn shard(name: &str, gb: f64, kind: ShardKind, hot: f64) -> Shard {
        Shard { name: name.into(), bytes: (gb * GB as f64) as u64, kind, hotness: hot }
    }

    #[test]
    fn fleet_profiles_and_classify() {
        let fleet = fleet_profiles();
        assert_eq!(fleet.len(), 11);
        let n4000 = profile_by_id("hp-stream-n4000").unwrap();
        assert_eq!(n4000.caps.isa.kernel_path(), "scalar");
        assert_eq!(classify(&n4000.caps), "hp-stream-n4000");
        let i3 = profile_by_id("i3-avx1").unwrap();
        assert_eq!(i3.caps.isa.kernel_path(), "avx1");
        let moto = profile_by_id("moto-g-stylus-2025").unwrap();
        assert!(matches!(moto.caps.swap_guard(), SwapGuard::RamBoostExcluded(_)));
        // RAM-Boost never counted usable
        assert!(moto.caps.usable_ram() < 8 * GB);
    }


    #[test]
    fn exact_hardware_profiles_isa_ram_link_role() {
        // (id, kernel, ram_gb, usable_gb, usb_gbps, link_gbps, role)
        let cases = [
            ("lenovo-phaser360-n4000", "scalar", 4.0, 3.0, 5.0, 0.40, ProfileRole::WeakSpecialist),
            ("oneplus-nord-n200-de2118", "neon-sdot", 4.0, 2.75, 0.48, 0.30, ProfileRole::WeakSpecialist),
            ("samsung-tab-a7-lite", "neon", 3.0, 2.0, 0.48, 0.30, ProfileRole::WeakSpecialist),
            ("honor-p20-lite-ane-lx3", "neon", 4.0, 2.75, 0.48, 0.30, ProfileRole::WeakSpecialist),
            ("dell-optiplex-3010-i3-3220", "avx1", 16.0, 14.0, 0.48, 0.94, ProfileRole::MoeVault),
        ];
        for (id, kernel, ram, usable, usb, link, role) in cases {
            let p = profile_by_id(id).unwrap_or_else(|| panic!("missing {id}"));
            assert_eq!(p.caps.isa.kernel_path(), kernel, "{id}");
            assert_eq!(p.caps.ram_bytes, (ram * GB as f64) as u64, "{id}");
            assert_eq!(p.caps.usable_ram(), (usable * GB as f64) as u64, "{id} usable");
            assert_eq!(p.usb_gbps, usb, "{id} usb ceiling");
            assert_eq!(p.caps.link_gbps, link, "{id} usable link");
            assert_eq!(p.role, role, "{id} role");
            assert!(!p.soc.is_empty() && !p.gpu.is_empty() && !p.signatures.is_empty(), "{id} metadata");
        }
        // ISA traps, explicitly:
        let phaser = profile_by_id("lenovo-phaser360-n4000").unwrap();
        assert!(!phaser.caps.isa.avx && !phaser.caps.isa.avx2, "N4000 has NO AVX");
        assert_eq!(phaser.preferred_transport, Transport::Mdns);
        let nord = profile_by_id("oneplus-nord-n200-de2118").unwrap();
        assert!(nord.caps.isa.neon && nord.caps.isa.sdot, "SD480 NEON+SDOT");
        assert!(nord.soc.contains("Snapdragon 480") && nord.gpu.contains("Adreno 619"));
        for id in ["samsung-tab-a7-lite", "honor-p20-lite-ane-lx3"] {
            let p = profile_by_id(id).unwrap();
            assert!(p.caps.isa.neon && !p.caps.isa.sdot, "{id}: A53 has no SDOT");
            assert!(p.caps.is_weak(), "{id} weak");
            assert_eq!(p.preferred_transport, Transport::AdbForward);
        }
        let opti = profile_by_id("dell-optiplex-3010-i3-3220").unwrap();
        assert!(opti.caps.isa.avx && !opti.caps.isa.avx2 && !opti.caps.isa.fma, "i3-3220 AVX1 only");
        assert_eq!(opti.dense_cap_bytes, 2 * GB);
        assert_eq!(opti.preferred_transport, Transport::LanTcp);
        assert!(!opti.caps.is_weak());
        // Existing fleet + generic universal kept.
        for id in ["hp-stream-n4000", "i9-rtx3070", "i3-avx1", "lenovo-duet5", "pixel-7-pro", "moto-g-stylus-2025"] {
            assert!(profile_by_id(id).is_some(), "existing {id} kept");
        }
    }

    #[test]
    fn classify_signatures_exact_and_guarded() {
        let sig = |model, board, soc, cpu| DeviceSignature { model, board, soc, cpu };
        let phaser = profile_by_id("lenovo-phaser360-n4000").unwrap();
        assert_eq!(classify_signature(&sig("", "phaser360", "", ""), &phaser.caps), "lenovo-phaser360-n4000");
        assert_eq!(classify_signature(&sig("Lenovo Chromebook C340-11", "", "", ""), &phaser.caps), "lenovo-phaser360-n4000");
        // Same N4000 CPU string: ChromeOS -> Phaser, Linux -> HP Stream.
        assert_eq!(classify_signature(&sig("", "", "", "Intel Celeron N4000"), &phaser.caps), "lenovo-phaser360-n4000");
        let hp = profile_by_id("hp-stream-n4000").unwrap();
        assert_eq!(classify_signature(&sig("", "", "", "Intel Celeron N4000"), &hp.caps), "hp-stream-n4000");
        let nord = profile_by_id("oneplus-nord-n200-de2118").unwrap();
        assert_eq!(classify_signature(&sig("DE2118", "", "", ""), &nord.caps), "oneplus-nord-n200-de2118");
        assert_eq!(classify_signature(&sig("", "", "SM4350", ""), &nord.caps), "oneplus-nord-n200-de2118");
        let tab = profile_by_id("samsung-tab-a7-lite").unwrap();
        assert_eq!(classify_signature(&sig("SM-T225", "", "", ""), &tab.caps), "samsung-tab-a7-lite");
        assert_eq!(classify_signature(&sig("", "", "MT8768T", ""), &tab.caps), "samsung-tab-a7-lite");
        let honor = profile_by_id("honor-p20-lite-ane-lx3").unwrap();
        assert_eq!(classify_signature(&sig("ANE-LX3", "", "", ""), &honor.caps), "honor-p20-lite-ane-lx3");
        assert_eq!(classify_signature(&sig("", "", "Kirin 659", ""), &honor.caps), "honor-p20-lite-ane-lx3");
        let opti = profile_by_id("dell-optiplex-3010-i3-3220").unwrap();
        assert_eq!(classify_signature(&sig("OptiPlex 3010", "", "", ""), &opti.caps), "dell-optiplex-3010-i3-3220");
        assert_eq!(classify_signature(&sig("", "", "", "Intel Core i3-3220"), &opti.caps), "dell-optiplex-3010-i3-3220");
        // Caps-only heuristics + ambiguity honesty.
        assert_eq!(classify(&phaser.caps), "lenovo-phaser360-n4000");
        assert_eq!(classify(&hp.caps), "hp-stream-n4000");
        assert_eq!(classify(&opti.caps), "dell-optiplex-3010-i3-3220");
        assert_eq!(classify(&profile_by_id("i3-avx1").unwrap().caps), "i3-avx1");
        assert_eq!(classify(&nord.caps), "oneplus-nord-n200-de2118");
        assert_eq!(classify(&tab.caps), "samsung-tab-a7-lite");
        // 4 GB A53 Android caps alone: Tab-4GB vs P20 Lite is ambiguous.
        assert_eq!(classify(&honor.caps), "generic-unknown");
        // Unknown device stays generic universal.
        let unknown = caps(6.0, 0.0, 15.0, 1.5, IsaFeatures { neon: true, ..Default::default() }, "aarch64", "linux", 4);
        assert_eq!(classify_signature(&sig("Acme Tab X", "acme", "AcmeSoC", ""), &unknown), "generic-unknown");
    }

    #[test]
    fn profile_from_probe_applies_probe_truth() {
        let sig = |model| DeviceSignature { model, ..Default::default() };
        // Tab 4 GB variant upgrades from the 3 GB floor.
        let mut probed = profile_by_id("samsung-tab-a7-lite").unwrap().caps;
        probed.ram_bytes = 4 * GB;
        let p = profile_from_probe(&sig("SM-T220"), &probed);
        assert_eq!(p.id, "samsung-tab-a7-lite");
        assert_eq!(p.caps.usable_ram(), 11 * GB / 4); // 2.75 GB
        // OptiPlex probed at Dell's rated 8 GB is never inflated to 16.
        let mut probed = profile_by_id("dell-optiplex-3010-i3-3220").unwrap().caps;
        probed.ram_bytes = 8 * GB;
        let p = profile_from_probe(&sig("OptiPlex 3010"), &probed);
        assert_eq!(p.caps.ram_bytes, 8 * GB);
        assert_eq!(p.caps.usable_ram(), 6 * GB);
        // Probe that does not confirm SDOT strips the SDOT kernel path.
        let mut probed = profile_by_id("oneplus-nord-n200-de2118").unwrap().caps;
        probed.isa.sdot = false;
        let p = profile_from_probe(&sig("DE2118"), &probed);
        assert_eq!(p.caps.isa.kernel_path(), "neon");
        // Measured link wins.
        probed.link_gbps = 0.12;
        let p = profile_from_probe(&sig("DE2118"), &probed);
        assert_eq!(p.caps.link_gbps, 0.12);
    }

    #[test]
    fn allocator_vault_and_weak_specialist_roles() {
        let mk = |id: &str, profile: &str| ClusterNode::simulated(id, &profile_by_id(profile).unwrap());
        let anchor = mk("anchor", "i9-rtx3070");
        let vault = mk("vault", "dell-optiplex-3010-i3-3220");
        let phaser = mk("phaser", "lenovo-phaser360-n4000");
        let nord = mk("nord", "oneplus-nord-n200-de2118");
        let tab = mk("tab", "samsung-tab-a7-lite");
        let honor = mk("honor", "honor-p20-lite-ane-lx3");
        let nodes = vec![&anchor, &vault, &phaser, &nord, &tab, &honor];
        let shards = vec![
            shard("dense", 6.0, ShardKind::Dense, 0.0),
            shard("hot", 2.0, ShardKind::MoeExpert, 0.9),
            shard("cold-0", 3.0, ShardKind::MoeExpert, 0.05),
            shard("cold-1", 3.0, ShardKind::MoeExpert, 0.05),
            shard("cold-2", 3.0, ShardKind::MoeExpert, 0.02),
            shard("pseudo", 0.05, ShardKind::PseudoSpecialist, 0.0),
            shard("router", 0.01, ShardKind::Router, 0.0),
        ];
        let plan = allocate(&nodes, &shards, 48, 2048).unwrap();
        let at = |name: &str| plan.assignments.iter().find(|a| a.shard == name).unwrap();
        assert_eq!(at("dense").node_id, "anchor");
        assert_eq!(at("hot").node_id, "anchor");
        for cold in ["cold-0", "cold-1", "cold-2"] {
            assert_eq!(at(cold).node_id, "vault", "{cold} belongs in the vault");
            assert_eq!(at(cold).role, NodeRole::ColdExpertHost);
        }
        for spec in ["pseudo", "router"] {
            let a = at(spec);
            assert!(["phaser", "nord", "tab", "honor"].contains(&a.node_id.as_str()), "{spec} on weak specialist, got {}", a.node_id);
            assert_eq!(a.role, NodeRole::WeakSpecialist);
        }
        assert!(plan.warnings.iter().any(|w| w.contains("MoE vault")), "vault warning: {:?}", plan.warnings);
        // Pre-cache ETA respects exact link rates: same bytes over
        // 0.30 Gbps ADB take ~3x longer than over 0.94 Gbps GbE.
        let pre = precache_plan(&plan, &nodes);
        let cold_eta = pre.iter().find(|e| e.shard == "cold-0").unwrap().eta_secs;
        assert!((cold_eta - 3.0 * 8.0 / 0.94).abs() < 0.5, "vault eta {cold_eta}");
    }

    #[test]
    fn allocator_dense_cap_binds_only_with_strong_alternative() {
        let mk = |id: &str, profile: &str| ClusterNode::simulated(id, &profile_by_id(profile).unwrap());
        let vault = mk("vault", "dell-optiplex-3010-i3-3220");
        // Lone vault hosts a whole dense model (cap does not bind).
        let plan = allocate(&[&vault], &[shard("dense", 6.0, ShardKind::Dense, 0.0)], 32, 1024).unwrap();
        assert_eq!(plan.assignments[0].node_id, "vault");
        // With a strong alternative whose RAM cannot take both dense
        // shards, the 2 GB vault cap refuses the overflow dense shard
        // even though vault RAM could physically hold it.
        let mut strong_caps = caps(4.6, 0.0, 30.0, 10.0, IsaFeatures { avx2: true, fma: true, ..Default::default() }, "x86_64", "linux", 8);
        strong_caps.link_gbps = 1.0;
        let strong = ClusterNode::simulated("strong", &generic_profile(strong_caps));
        let shards = vec![shard("dense-a", 3.0, ShardKind::Dense, 0.0), shard("dense-b", 3.0, ShardKind::Dense, 0.0)];
        assert!(allocate(&[&strong, &vault], &shards, 32, 1024).is_err(), "dense cap must bind");
        // But cold experts overflow into the vault freely.
        let shards = vec![
            shard("dense", 3.0, ShardKind::Dense, 0.0),
            shard("cold", 9.0, ShardKind::MoeExpert, 0.01),
        ];
        let plan = allocate(&[&strong, &vault], &shards, 32, 1024).unwrap();
        assert_eq!(plan.assignments.iter().find(|a| a.shard == "cold").unwrap().node_id, "vault");
    }

    #[test]
    fn generic_unknown_device_joins() {
        let c = caps(6.0, 0.0, 15.0, 1.5, IsaFeatures { neon: true, ..Default::default() }, "aarch64", "linux", 4);
        let p = generic_profile(c);
        assert_eq!(p.id, "generic-unknown");
        let node = ClusterNode::simulated("unknown-1", &p);
        let nodes = vec![&node];
        let plan = allocate(&nodes, &[shard("dense", 2.0, ShardKind::Dense, 0.0)], 28, 1024).unwrap();
        assert_eq!(plan.assignments[0].node_id, "unknown-1");
    }

    #[test]
    fn allocator_moe_weak_specialist() {
        let fleet = simulated_fleet();
        let nodes: Vec<&ClusterNode> = fleet.iter().collect();
        let shards = vec![
            shard("dense-0", 6.0, ShardKind::Dense, 0.0),
            shard("expert-hot", 2.0, ShardKind::MoeExpert, 0.9),
            shard("expert-cold", 1.0, ShardKind::MoeExpert, 0.05),
            shard("pseudo", 0.05, ShardKind::PseudoSpecialist, 0.0),
            shard("router", 0.01, ShardKind::Router, 0.0),
        ];
        let plan = allocate(&nodes, &shards, 48, 2048).unwrap();
        let dense = plan.assignments.iter().find(|a| a.shard == "dense-0").unwrap();
        let dense_node = fleet.iter().find(|n| n.id == dense.node_id).unwrap();
        assert!(!dense_node.caps.is_weak(), "dense must not land on weak node");
        // Full 11-node fleet pool headroom > 48 GB, so KV upgrades to
        // Q8; Q4 remains the default below that (tier_and_kv_scaling).
        assert_eq!(plan.kv.kv_bits, 8, "Q8 KV when pool headroom > 48 GB");
        assert!(!plan.warnings.is_empty(), "RAM-Boost/scalar warnings expected");
        let pre = precache_plan(&plan, &nodes);
        assert_eq!(pre.len(), shards.len());
        assert!(pre[0].bytes >= pre[pre.len() - 1].bytes);
    }

    #[test]
    fn allocator_rejects_over_pool() {
        let fleet = simulated_fleet();
        let nodes: Vec<&ClusterNode> = fleet.iter().collect();
        let err = allocate(&nodes, &[shard("huge", 500.0, ShardKind::Dense, 0.0)], 48, 2048);
        assert!(err.is_err());
    }

    #[test]
    fn registry_discovery_expiry() {
        let mut reg = NodeRegistry::new();
        for n in simulated_fleet() {
            reg.upsert(n);
        }
        assert_eq!(reg.len(), 11);
        assert!(reg.pool_usable_bytes() > 30 * GB);
        assert!(reg.heartbeat("fleet-0"));
        assert!(!reg.heartbeat("nope"));
        let dead = reg.expire(Duration::from_secs(0));
        // last_seen == now, cutoff == now: not expired (strict <)
        assert!(dead.is_empty());
        assert_eq!(
            parse_adb_devices("List of devices attached\nABC123\tdevice\nXYZ\toffline\n"),
            vec![("ABC123".to_string(), "device".to_string())]
        );
        assert_eq!(
            parse_mdns_announce("id=n1;host=192.168.1.5;port=8765"),
            Some(("n1".into(), "192.168.1.5".into(), 8765))
        );
    }

    #[test]
    fn hot_swap_hysteresis_and_checkpoint() {
        let fleet = simulated_fleet();
        let nodes: Vec<&ClusterNode> = fleet.iter().collect();
        let shards = vec![shard("dense", 4.0, ShardKind::Dense, 0.0)];
        let plan = allocate(&nodes, &shards, 32, 1024).unwrap();
        let mut moved_plan = plan.clone();
        moved_plan.assignments[0].node_id = "fleet-3".into();
        // mid-turn: deferred
        assert!(!hot_swap_decision(&plan, &moved_plan, false, false, 9999, 60).apply);
        // cooldown: blocked
        assert!(!hot_swap_decision(&plan, &moved_plan, true, false, 10, 60).apply);
        // turn boundary after cooldown: apply
        assert!(hot_swap_decision(&plan, &moved_plan, true, false, 9999, 60).apply);
        // node lost overrides
        assert!(hot_swap_decision(&plan, &moved_plan, false, true, 0, 60).apply);
        let ck = checkpoint(&plan, b"session-state");
        let (restored, state) = restore_checkpoint(&ck).unwrap();
        assert_eq!(restored.assignments.len(), 1);
        assert_eq!(state, b"session-state");
        let mut bad = ck.clone();
        bad[20] ^= 0xff;
        assert!(restore_checkpoint(&bad).is_err());
    }

    #[test]
    fn tier_and_kv_scaling() {
        assert_eq!(tier_for_pool(1 * GB), PoolTier::Pseudo);
        assert_eq!(tier_for_pool(20 * GB), PoolTier::Large);
        assert_eq!(tier_for_pool(60 * GB), PoolTier::Xl);
        let kv = kv_default(32 * GB, 12 * GB, 48, 2048);
        assert_eq!(kv.kv_bits, 4);
        assert!(kv.context_tokens >= 4096);
    }

    #[test]
    fn local_probe_sane() {
        let n = local_node();
        assert!(n.caps.mem_bandwidth_gbps > 0.0);
        assert!(n.caps.bench_score > 0.0);
        assert!(!n.caps.isa.kernel_path().is_empty());
    }
    #[test]
    fn edge_nan_inf_duplicates_overflow_no_panic() {
        let mut c = caps(8.0, 0.0, f64::NAN, f64::INFINITY, IsaFeatures::default(), "x86_64", "linux", 4);
        assert!(c.weight().is_finite());
        c.mem_bandwidth_gbps = f64::INFINITY; c.bench_score = f64::NAN;
        assert!(c.weight().is_finite());
        let p = generic_profile(c);
        let n1 = ClusterNode::simulated("dup", &p);
        let n2 = ClusterNode::simulated("dup", &p);
        assert!(allocate(&[&n1, &n2], &[shard("a", 1.0, ShardKind::Dense, f64::NAN)], 1, 1).is_err());
        let shards = vec![Shard{name:"x".into(),bytes:u64::MAX,kind:ShardKind::Dense,hotness:f64::INFINITY},
                          Shard{name:"y".into(),bytes:u64::MAX,kind:ShardKind::Dense,hotness:-5.0}];
        assert!(allocate(&[&n1], &shards, u32::MAX, u32::MAX).is_err());
        let kv = kv_default(u64::MAX, 0, u32::MAX, u32::MAX);
        assert!(kv.context_tokens >= 512);
        assert_eq!(parse_mdns_announce(";;garbage;id=;host=h;port=0"), None);
        assert_eq!(parse_mdns_announce("junk;id=a;host=h;port=9;"), Some(("a".into(),"h".into(),9)));
        assert!(parse_adb_devices("* daemon started\n\nABC unauthorized").is_empty());
    }

    #[test]
    fn allocator_backtracks_fragmentation() {
        let mk = |id: &str, usable_gb: f64, bench: f64, bw: f64| {
            let mut c = caps(usable_gb * 8.0 / 7.0, 0.0, bw, bench, IsaFeatures{avx2:true,..Default::default()}, "x86_64", "linux", 4);
            c.link_gbps = 1.0;
            ClusterNode { id: id.into(), name: id.into(), transport: Transport::Local, endpoint: id.into(), caps: c, profile: "generic-unknown".into(), last_seen_unix: now_unix(), healthy: true }
        };
        let strong_small = mk("s", 8.0, 100.0, 100.0);
        let large = mk("l", 12.0, 1.0, 1.0);
        let shards = vec![shard("a",6.0,ShardKind::Dense,0.0),shard("b",6.0,ShardKind::Dense,0.0),
                          shard("c",4.0,ShardKind::Dense,0.0),shard("d",4.0,ShardKind::Dense,0.0)];
        let plan = allocate(&[&strong_small,&large], &shards, 32, 1024).expect("feasible via backtracking");
        assert_eq!(plan.assignments.len(), 4);
        for (id, bytes) in &plan.per_node_bytes {
            let cap = if id=="s" { strong_small.caps.total_usable() } else { large.caps.total_usable() };
            assert!(*bytes <= cap);
        }
    }

    #[test]
    fn checkpoint_corruption_fuzz() {
        let fleet = simulated_fleet();
        let nodes: Vec<&ClusterNode> = fleet.iter().collect();
        let plan = allocate(&nodes, &[shard("dense",1.0,ShardKind::Dense,0.0)], 32, 1024).unwrap();
        let ck = checkpoint(&plan, b"state");
        for cut in 0..ck.len() { assert!(restore_checkpoint(&ck[..cut]).is_err(), "cut {cut}"); }
        let mut trail = ck.clone(); trail.push(0);
        assert!(restore_checkpoint(&trail).is_err());
        // deterministic byte-flip fuzz: never panic, checksum rejects
        let mut seed = 0x12345678u64;
        for _ in 0..500 {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            let mut bad = ck.clone();
            let i = (seed >> 33) as usize % bad.len();
            bad[i] ^= (seed >> 16) as u8 | 1;
            let _ = restore_checkpoint(&bad); // must not panic
        }
    }

    #[test]
    fn allocator_random_fuzz_invariants() {
        let mut seed = 0x9e3779b97f4a7c15u64;
        let mut rnd = move || { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; seed };
        for _case in 0..200 {
            let nn = 1 + (rnd() % 6) as usize;
            let mut nodes_owned = Vec::new();
            for i in 0..nn {
                let ram = ((rnd() % 1600) as f64) / 100.0; // 0..16 GB incl tiny
                let bench = [f64::NAN, 0.0, 0.5, 2.0, 50.0][(rnd() % 5) as usize];
                let c = caps(ram, 0.0, (rnd() % 50) as f64, bench, IsaFeatures::default(), "x86_64", "linux", 2);
                nodes_owned.push(ClusterNode::simulated(&format!("n{i}"), &generic_profile(c)));
            }
            let nodes: Vec<&ClusterNode> = nodes_owned.iter().collect();
            let ns = (rnd() % 10) as usize;
            let shards: Vec<Shard> = (0..ns).map(|i| Shard {
                name: format!("s{i}"), bytes: (rnd() % 8_000_000_000),
                kind: [ShardKind::Dense, ShardKind::MoeExpert, ShardKind::Router, ShardKind::Embedding][(rnd()%4) as usize],
                hotness: [f64::NAN, -1.0, 0.0, 0.5, 2.0][(rnd()%5) as usize],
            }).collect();
            if let Ok(plan) = allocate(&nodes, &shards, 32, 1024) {
                assert_eq!(plan.assignments.len(), shards.len());
                for (id, bytes) in &plan.per_node_bytes {
                    let cap = nodes_owned.iter().find(|n| &n.id == id).unwrap().caps.total_usable();
                    assert!(*bytes <= cap, "node {id} over capacity");
                }
                let total: u64 = plan.assignments.iter().map(|a| a.bytes).sum();
                assert_eq!(total, shards.iter().map(|s| s.bytes).sum::<u64>());
            }
        }
    }
}

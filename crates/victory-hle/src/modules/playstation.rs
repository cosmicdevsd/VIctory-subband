//! PlayStation pads read over HID, for hosts where they are not XInput
//! devices (no Steam Input or DS4Windows): DualShock 4 (both models and the
//! wireless adapter) and DualSense (and Edge), over USB and Bluetooth. Each
//! input report becomes the same [`PadState`] an XInput pad gives, by the
//! Xbox layout: cross A, circle B, square X, triangle Y, Options Menu,
//! Share/Create and the touchpad click View. Rumble goes to USB pads (a
//! Bluetooth output report needs a checksum and is not sent).
//!
//! `VICTORY_PLAYSTATION=0` turns it off.
use super::{
    A, B, DOWN, LEFT, LEFT_SHOULDER, LEFT_STICK, MENU, PadState, RIGHT, RIGHT_SHOULDER,
    RIGHT_STICK, UP, VIEW, X, Y,
};

/// Sony's USB vendor id.
pub(super) const SONY: u16 = 0x054C;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Model {
    DualShock4,
    DualSense,
}

/// The model of a Sony product id, if it is a pad this reads.
pub(super) fn model(product: u16) -> Option<Model> {
    match product {
        0x05C4 | 0x09CC | 0x0BA0 => Some(Model::DualShock4),
        0x0CE6 | 0x0DF2 => Some(Model::DualSense),
        _ => None,
    }
}

/// The pad's byte layout in one report: where the sticks, the three button
/// bytes and the triggers start.
struct Layout {
    sticks: usize,
    buttons: usize,
    triggers: usize,
}

/// The layout of a report (its first byte is the report id), or None for a
/// report that carries no pad state.
fn layout(model: Model, report: &[u8]) -> Option<Layout> {
    let id = *report.first()?;
    let l = match (model, id, report.len()) {
        // DualShock 4 over USB, and the short report both pads send over
        // Bluetooth before their full one is asked for.
        (Model::DualShock4, 0x01, _) => Layout { sticks: 1, buttons: 5, triggers: 8 },
        // DualShock 4 over Bluetooth, full report: two bytes later.
        (Model::DualShock4, 0x11, _) => Layout { sticks: 3, buttons: 7, triggers: 10 },
        // DualSense over USB: triggers before the buttons.
        (Model::DualSense, 0x01, n) if n >= 64 => Layout { sticks: 1, buttons: 8, triggers: 5 },
        // DualSense's short Bluetooth report: the DualShock 4 layout.
        (Model::DualSense, 0x01, _) => Layout { sticks: 1, buttons: 5, triggers: 8 },
        // DualSense over Bluetooth, full report: one byte later than USB.
        (Model::DualSense, 0x31, _) => Layout { sticks: 2, buttons: 9, triggers: 6 },
        _ => return None,
    };
    (report.len() > l.sticks + 3 && report.len() > l.buttons + 2 && report.len() > l.triggers + 1).then_some(l)
}

/// The pad state in an input report, or None for a report of another kind.
/// Raw values, no dead zone (as the XInput path): titles apply their own.
pub(super) fn parse(model: Model, report: &[u8]) -> Option<PadState> {
    let l = layout(model, report)?;
    // 0..255 with 128 the middle; HID's y grows downwards, ours upwards.
    let axis = |v: u8| ((f32::from(v) - 128.0) / 127.0).clamp(-1.0, 1.0);
    let s = &report[l.sticks..l.sticks + 4];
    let b0 = report[l.buttons];
    let b1 = report[l.buttons + 1];
    let b2 = report[l.buttons + 2];
    let mut buttons = match b0 & 0x0F {
        0 => UP,
        1 => UP | RIGHT,
        2 => RIGHT,
        3 => DOWN | RIGHT,
        4 => DOWN,
        5 => DOWN | LEFT,
        6 => LEFT,
        7 => UP | LEFT,
        _ => 0,
    };
    for (byte, bit, ours) in [
        (b0, 0x10, X),              // square
        (b0, 0x20, A),              // cross
        (b0, 0x40, B),              // circle
        (b0, 0x80, Y),              // triangle
        (b1, 0x01, LEFT_SHOULDER),  // L1
        (b1, 0x02, RIGHT_SHOULDER), // R1
        (b1, 0x10, VIEW),           // Share / Create
        (b1, 0x20, MENU),           // Options
        (b1, 0x40, LEFT_STICK),     // L3
        (b1, 0x80, RIGHT_STICK),    // R3
        (b2, 0x02, VIEW),           // touchpad click
    ] {
        if byte & bit != 0 {
            buttons |= ours;
        }
    }
    Some(PadState {
        buttons,
        left_trigger: f32::from(report[l.triggers]) / 255.0,
        right_trigger: f32::from(report[l.triggers + 1]) / 255.0,
        left_x: axis(s[0]),
        left_y: -axis(s[1]),
        right_x: axis(s[2]),
        right_y: -axis(s[3]),
    })
}

/// The USB output report that sets the motors (low frequency left, high
/// right, 0..65535), or None for a model this does not drive.
pub(super) fn rumble_report(model: Model, low: u16, high: u16) -> Vec<u8> {
    let (low, high) = ((low >> 8) as u8, (high >> 8) as u8);
    match model {
        // Report 5: flags (motors), two bytes, the weak (right) motor, the strong (left).
        Model::DualShock4 => {
            let mut r = vec![0u8; 32];
            r[0] = 0x05;
            r[1] = 0x01;
            r[4] = high;
            r[5] = low;
            r
        }
        // Report 2: flags (compatible vibration, haptics select), the right
        // motor, the left.
        Model::DualSense => {
            let mut r = vec![0u8; 48];
            r[0] = 0x02;
            r[1] = 0x03;
            r[3] = high;
            r[4] = low;
            r
        }
    }
}

#[cfg(windows)]
pub(super) mod host {
    use std::time::{Duration, Instant};

    use hidapi::{HidApi, HidDevice};

    use super::*;

    /// How often the device list is read again for pads plugged in or paired.
    const RESCAN: Duration = Duration::from_secs(2);

    struct Pad {
        device: HidDevice,
        model: Model,
        usb: bool,
        path: std::ffi::CString,
        last: PadState,
    }

    #[derive(Default)]
    pub(in super::super) struct Pads {
        api: Option<HidApi>,
        pads: Vec<Pad>,
        scanned: Option<Instant>,
    }

    pub(in super::super) fn enabled() -> bool {
        std::env::var_os("VICTORY_PLAYSTATION").is_none_or(|v| v != "0")
    }

    impl Pads {
        fn rescan(&mut self) {
            if self.scanned.is_some_and(|t| t.elapsed() < RESCAN) {
                return;
            }
            self.scanned = Some(Instant::now());
            if self.api.is_none() {
                match HidApi::new() {
                    Ok(api) => self.api = Some(api),
                    Err(e) => {
                        tracing::warn!(error = %e, "PlayStation pads: HID could not be opened");
                        return;
                    }
                }
            }
            let Some(api) = self.api.as_mut() else { return };
            if api.reset_devices().and_then(|_| api.add_devices(SONY, 0)).is_err() {
                return;
            }
            for info in api.device_list() {
                let Some(model) = model(info.product_id()) else { continue };
                // The pad's gamepad collection only (a DualSense lists its audio too).
                if info.usage_page() != 0x01 || info.usage() != 0x05 {
                    continue;
                }
                if self.pads.iter().any(|p| p.path.as_c_str() == info.path()) {
                    continue;
                }
                let Ok(device) = info.open_device(api) else { continue };
                let _ = device.set_blocking_mode(false);
                let usb = matches!(info.bus_type(), hidapi::BusType::Usb);
                if model == Model::DualShock4 && !usb {
                    // Asking for the calibration makes a Bluetooth DualShock 4 send its full report.
                    let mut feature = [0u8; 64];
                    feature[0] = 0x02;
                    let _ = device.get_feature_report(&mut feature);
                }
                if model == Model::DualSense && !usb {
                    let mut feature = [0u8; 64];
                    feature[0] = 0x05;
                    let _ = device.get_feature_report(&mut feature);
                }
                tracing::info!(?model, usb, product = format!("{:04x}", info.product_id()), "PlayStation pad connected");
                self.pads.push(Pad { device, model, usb, path: info.path().to_owned(), last: PadState::default() });
            }
        }

        /// The state of the `n`th PlayStation pad, None when there is none.
        pub(in super::super) fn pad(&mut self, n: usize) -> Option<PadState> {
            self.rescan();
            let pad = self.pads.get_mut(n)?;
            let mut buf = [0u8; 128];
            // Every report waiting, so the state is the newest.
            loop {
                match pad.device.read_timeout(&mut buf, 0) {
                    Ok(0) => break,
                    Ok(len) => {
                        if let Some(state) = parse(pad.model, &buf[..len]) {
                            pad.last = state;
                        }
                    }
                    Err(_) => {
                        // Unplugged or unpaired.
                        tracing::info!(model = ?pad.model, "PlayStation pad disconnected");
                        self.pads.remove(n);
                        return None;
                    }
                }
            }
            Some(self.pads[n].last)
        }

        pub(in super::super) fn rumble(&mut self, n: usize, low: u16, high: u16) {
            if let Some(pad) = self.pads.get(n).filter(|p| p.usb) {
                let _ = pad.device.write(&rumble_report(pad.model, low, high));
            }
        }
    }

    /// Reads a connected pad for three seconds (hold a button to see it).
    /// `cargo test -p victory-hle --lib playstation::host -- --ignored --nocapture`
    #[test]
    #[ignore = "needs a PlayStation pad connected"]
    fn live() {
        let mut pads = Pads::default();
        let start = Instant::now();
        let mut seen = None;
        while start.elapsed() < Duration::from_secs(3) {
            if let Some(state) = pads.pad(0) {
                if seen != Some(state) {
                    println!("{state:?}");
                    seen = Some(state);
                }
            }
            std::thread::sleep(Duration::from_millis(8));
        }
        println!("pads: {}", pads.pads.iter().map(|p| format!("{:?} usb={}", p.model, p.usb)).collect::<Vec<_>>().join(", "));
        assert!(seen.is_some(), "no PlayStation pad read");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ds4_usb(lx: u8, ly: u8, b0: u8, b1: u8, b2: u8, l2: u8, r2: u8) -> Vec<u8> {
        let mut r = vec![0u8; 64];
        r[0] = 0x01;
        r[1] = lx;
        r[2] = ly;
        r[3] = 128;
        r[4] = 128;
        r[5] = b0;
        r[6] = b1;
        r[7] = b2;
        r[8] = l2;
        r[9] = r2;
        r
    }

    #[test]
    fn models() {
        assert_eq!(model(0x05C4), Some(Model::DualShock4));
        assert_eq!(model(0x09CC), Some(Model::DualShock4));
        assert_eq!(model(0x0CE6), Some(Model::DualSense));
        assert_eq!(model(0x0DF2), Some(Model::DualSense));
        assert_eq!(model(0x0268), None); // DualShock 3: not read
    }

    #[test]
    fn dualshock4_over_usb() {
        // Cross and the D-pad's up-right, Options and L1, L2 full, the left stick up.
        let p = parse(Model::DualShock4, &ds4_usb(128, 0, 0x20 | 1, 0x20 | 0x01, 0, 255, 0)).unwrap();
        assert_eq!(p.buttons, A | UP | RIGHT | MENU | LEFT_SHOULDER);
        assert_eq!(p.left_trigger, 1.0);
        assert_eq!(p.right_trigger, 0.0);
        assert!(p.left_y > 0.99, "up is positive");
        assert!(p.left_x.abs() < 0.01);
        // Nothing pressed: the D-pad's 8 is no direction.
        let idle = parse(Model::DualShock4, &ds4_usb(128, 128, 8, 0, 0, 0, 0)).unwrap();
        assert_eq!(idle.buttons, 0);
    }

    #[test]
    fn dualshock4_over_bluetooth_is_two_bytes_later() {
        let usb = ds4_usb(255, 128, 0x40 | 8, 0x10, 0x02, 0, 128);
        let mut bt = vec![0x11, 0xC0, 0x00];
        bt.extend_from_slice(&usb[1..]);
        bt.resize(78, 0);
        let (a, b) = (parse(Model::DualShock4, &usb).unwrap(), parse(Model::DualShock4, &bt).unwrap());
        assert_eq!(a, b);
        assert_eq!(a.buttons, B | VIEW);
        assert!(a.left_x > 0.99);
    }

    #[test]
    fn dualsense_over_usb_and_bluetooth() {
        let mut usb = vec![0u8; 64];
        usb[0] = 0x01;
        usb[1..5].copy_from_slice(&[128, 128, 0, 255]); // right stick left and down
        usb[5] = 10; // L2 a little
        usb[6] = 255; // R2 full
        usb[8] = 0x80 | 8; // triangle
        usb[9] = 0x80 | 0x02; // R3, R1
        let p = parse(Model::DualSense, &usb).unwrap();
        assert_eq!(p.buttons, Y | RIGHT_STICK | RIGHT_SHOULDER);
        assert_eq!(p.right_trigger, 1.0);
        assert!(p.right_x < -0.99 && p.right_y < -0.99);
        let mut bt = vec![0x31];
        bt.extend_from_slice(&usb);
        bt.resize(78, 0);
        assert_eq!(parse(Model::DualSense, &bt).unwrap(), p);
    }

    #[test]
    fn short_bluetooth_report_and_other_reports() {
        // A DualSense's short Bluetooth report has the DualShock 4 layout.
        let short = &ds4_usb(128, 128, 0x10 | 8, 0, 0, 0, 0)[..10];
        assert_eq!(parse(Model::DualSense, short).unwrap().buttons, X);
        assert_eq!(parse(Model::DualSense, &[0x05, 0, 0]), None);
        assert_eq!(parse(Model::DualShock4, &[]), None);
    }

    #[test]
    fn rumble_reports() {
        let r = rumble_report(Model::DualShock4, 0xFFFF, 0x8000);
        assert_eq!((r[0], r[4], r[5]), (0x05, 0x80, 0xFF));
        let r = rumble_report(Model::DualSense, 0x1000, 0xFFFF);
        assert_eq!((r[0], r[3], r[4]), (0x02, 0xFF, 0x10));
    }
}

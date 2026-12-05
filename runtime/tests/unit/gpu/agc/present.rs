use super::*;
use crate::present::d3d12::{Adapter, D3d12Presenter, Output, PresenterConfig, SlotSource};
use crate::present::handoff::{self, NtHandle};
use windows_sys::Win32::{Foundation::{HWND, LPARAM, LRESULT, WPARAM}, System::LibraryLoader::GetModuleHandleW, UI::WindowsAndMessaging::*};

unsafe extern "system" fn window_proc(window: HWND, message: u32, w: WPARAM, l: LPARAM) -> LRESULT { unsafe { DefWindowProcW(window, message, w, l) } }
struct TestWindow(HWND);
impl TestWindow {
    fn new() -> Self {
        let name: Vec<u16> = "AnyPS5 native GPU shared presentation\0".encode_utf16().collect();
        let instance = unsafe { GetModuleHandleW(std::ptr::null()) };
        let class = WNDCLASSW { lpfnWndProc: Some(window_proc), hInstance: instance, lpszClassName: name.as_ptr(), ..unsafe { std::mem::zeroed() } };
        // The tests of one process share the class.
        let registered = unsafe { RegisterClassW(&class) } != 0;
        assert!(registered || unsafe { windows_sys::Win32::Foundation::GetLastError() } == windows_sys::Win32::Foundation::ERROR_CLASS_ALREADY_EXISTS);
        let window = unsafe { CreateWindowExW(0, name.as_ptr(), name.as_ptr(), WS_OVERLAPPEDWINDOW | WS_VISIBLE, 120, 120, 640, 360, std::ptr::null_mut(), std::ptr::null_mut(), instance, std::ptr::null()) };
        assert!(!window.is_null()); Self(window)
    }
    fn pump(&self) {
        let mut message = unsafe { std::mem::zeroed() };
        while unsafe { PeekMessageW(&mut message, std::ptr::null_mut(), 0, 0, PM_REMOVE) } != 0 { unsafe { TranslateMessage(&message); DispatchMessageW(&message); } }
    }
}
impl Drop for TestWindow { fn drop(&mut self) { unsafe { DestroyWindow(self.0); } } }

#[test]
#[ignore = "requires an active Windows desktop and real native AMD/D3D12 GPU queues"]
fn native_shared_slots_capture_overlay_reuse_and_resize() {
    let window = TestWindow::new();
    let mut device = Device::open().unwrap();
    let isa = crate::gpu::target::host_target(device.identity());
    let luid = (device.identity().luid_low, device.identity().luid_high);
    let mut display = NativeDisplay::new(&mut device, isa).unwrap();
    for (width, height) in [(64u32, 32u32), (96, 40)] {
        let canvas = Canvas::exact(width, height).unwrap();
        let mut config = PresenterConfig::new(width, height); config.readback = true;
        let mut presenter = D3d12Presenter::create(Adapter::Luid(luid.0, luid.1), Output::Window(window.0.cast()), SlotSource::Native, config).unwrap();
        let generation = handoff::next_generation();
        let mut target = Some(NativeTarget { window: window.0 as usize, generation, canvas, footprint: presenter.footprint(),
            slots: presenter.slot_handles().into_iter().map(|handle| NtHandle::duplicate(handle as usize).unwrap()).collect(),
            ready: NtHandle::duplicate(presenter.ready_fence_handle() as usize).unwrap(), copied: NtHandle::duplicate(presenter.copy_fence_handle() as usize).unwrap(), replaces_lost: false });
        let layout = KernelLayout { pitch: width, log2_block_width: 0, log2_block_height: 0, log2_block_bytes: 2, xor: 0, masks: [0; 16], mode: 0 };
        let mut main = device.allocate_kind((width * height * 4) as usize, MemoryKind::Device).unwrap();
        let mut overlay = device.allocate_kind((width * height * 4) as usize, MemoryKind::Device).unwrap();
        let descriptor = |address| DisplayBufferDesc { address, width, height, pixel_format: 0x8000_0000_0000_0000, tiling_mode: 1, pitch_in_pixel: width, dcc_address: 0, dcc_clear_color: 0, alignment: 4096 };
        let (main_desc, plane_desc) = (descriptor(main.address()), descriptor(overlay.address()));
        // Go beyond the swapchain's three initial buffers: a frozen desktop can
        // accept setup frames without ever consuming subsequent presents.
        for number in 1..=12 {
            window.pump();
            assert!(presenter.wait_for_frame(std::time::Duration::from_secs(2)).unwrap(),
                "frame {number}: the desktop did not consume the previous present; statistics {:?}",
                presenter.statistics());
            // CPU writes are test input fixtures, never a presentation conversion.
            let mut pixels = Vec::new();
            for y in 0..height { for x in 0..width { pixels.extend([number as u8 * 20 + (x % 16) as u8, 30 + (y % 16) as u8, 80, 255]); } }
            main.write(0, &pixels).unwrap();
            overlay.write(0, &[20u8, 10, 5, 128].repeat((width * height) as usize)).unwrap();
            display.capture_overlay(&mut device, Some(DisplaySource { desc: plane_desc, address: overlay.address(), layout, bytes: overlay.size() as u64, in_guest: false, image: None }), &[&overlay]).unwrap();
            // Simulate immediate guest reuse after VideoOut's overlay acknowledgement.
            overlay.fill(0).unwrap();
            display.present(&mut device, target.take(), NativeFrame { generation, number, buffer: Some(main_desc), plane: Some(plane_desc) },
                Some(DisplaySource { desc: main_desc, address: main.address(), layout, bytes: main.size() as u64, in_guest: false, image: None }), &[&main]).unwrap();
            presenter.present(number).unwrap();
            let output = presenter.read_back(number).unwrap();
            let footprint = presenter.footprint();
            for y in 0..height { for x in 0..width {
                let at = footprint.row_offset(y) as usize + x as usize * 4;
                let input = &pixels[(y as usize * width as usize + x as usize) * 4..][..4];
                let expected = [((u32::from(input[0]) * 127 + 127) / 255 + 20) as u8, ((u32::from(input[1]) * 127 + 127) / 255 + 10) as u8, ((80 * 127 + 127) / 255 + 5) as u8, 255];
                assert_eq!(&output[at..at + 4], &expected, "frame {number} pixel ({x},{y})");
            } }
        }
        presenter.wait_copied(presenter.frames()).unwrap();
    }
    let end = std::time::Instant::now() + std::time::Duration::from_secs(4);
    while std::time::Instant::now() < end { window.pump(); std::thread::sleep(std::time::Duration::from_millis(20)); }
}

/// The native device's target for `presenter`, as VideoOut's presenter thread posts it.
fn target_of(window: &TestWindow, presenter: &D3d12Presenter, canvas: Canvas, generation: u64, replaces_lost: bool) -> NativeTarget {
    NativeTarget { window: window.0 as usize, generation, canvas, footprint: presenter.footprint(),
        slots: presenter.slot_handles().into_iter().map(|handle| NtHandle::duplicate(handle as usize).unwrap()).collect(),
        ready: NtHandle::duplicate(presenter.ready_fence_handle() as usize).unwrap(), copied: NtHandle::duplicate(presenter.copy_fence_handle() as usize).unwrap(), replaces_lost }
}

#[test]
#[ignore = "requires an active Windows desktop and real native AMD/D3D12 GPU queues"]
fn native_window_keeps_consuming_full_size_frames() {
    let window = TestWindow::new();
    let mut device = Device::open().unwrap();
    let isa = crate::gpu::target::host_target(device.identity());
    let luid = (device.identity().luid_low, device.identity().luid_high);
    for (width, height) in [(64, 32), (3840, 2160)] {
        let mut display = NativeDisplay::new(&mut device, isa).unwrap();
        let canvas = Canvas::exact(width, height).unwrap();
        let mut presenter = D3d12Presenter::create(Adapter::Luid(luid.0, luid.1),
            Output::Window(window.0.cast()), SlotSource::Native, PresenterConfig::new(width, height)).unwrap();
        let generation = handoff::next_generation();
        let mut target = Some(target_of(&window, &presenter, canvas, generation, false));
        for number in 1..=12 {
            window.pump();
            assert!(presenter.wait_for_frame(std::time::Duration::from_secs(2)).unwrap(),
                "{width}x{height} frame {number}: {:?}", presenter.statistics());
            display.present(&mut device, target.take(), NativeFrame { generation, number,
                buffer: None, plane: None }, None, &[]).unwrap();
            presenter.present(number).unwrap();
            presenter.wait_copied(number).unwrap();
        }
        eprintln!("FULL_SIZE_PRESENT {width}x{height}: {:?}", presenter.statistics());
    }
}

/// A presenter whose D3D12 device goes away between the native conversion of a frame and its
/// copy (as on a Remote Desktop reconnect) fails that frame as device loss; a new presenter
/// replaces it on the same native device without the frame the old one never copied, and
/// presents what the native device converts for it.
#[test]
#[ignore = "requires an active Windows desktop and real native AMD/D3D12 GPU queues"]
fn a_presenter_that_lost_its_d3d12_device_is_replaced_by_a_new_generation() {
    let window = TestWindow::new();
    let mut device = Device::open().unwrap();
    let isa = crate::gpu::target::host_target(device.identity());
    let luid = (device.identity().luid_low, device.identity().luid_high);
    let mut display = NativeDisplay::new(&mut device, isa).unwrap();
    let (width, height) = (64u32, 32u32);
    let canvas = Canvas::exact(width, height).unwrap();
    let layout = KernelLayout { pitch: width, log2_block_width: 0, log2_block_height: 0, log2_block_bytes: 2, xor: 0, masks: [0; 16], mode: 0 };
    let mut main = device.allocate_kind((width * height * 4) as usize, MemoryKind::Device).unwrap();
    let desc = DisplayBufferDesc { address: main.address(), width, height, pixel_format: 0x8000_0000_0000_0000, tiling_mode: 1, pitch_in_pixel: width, dcc_address: 0, dcc_clear_color: 0, alignment: 4096 };
    let source = |main: &Buffer| DisplaySource { desc, address: main.address(), layout, bytes: main.size() as u64, in_guest: false, image: None };
    let create = || {
        let mut config = PresenterConfig::new(width, height); config.readback = true;
        D3d12Presenter::create(Adapter::Luid(luid.0, luid.1), Output::Window(window.0.cast()), SlotSource::Native, config).unwrap()
    };
    // Frame `number` of `generation`: the native device converts the main buffer, filled with
    // `value`, into the presenter's slot.
    let mut convert = |display: &mut NativeDisplay, device: &mut Device, target: Option<NativeTarget>, generation: u64, number: u64, value: u8| {
        main.write(0, &[value, value, value, 255].repeat((width * height) as usize)).unwrap();
        display.present(device, target, NativeFrame { generation, number, buffer: Some(desc), plane: None }, Some(source(&main)), &[&main])
    };
    let mut presenter = create();
    let generation = handoff::next_generation();
    let mut target = Some(target_of(&window, &presenter, canvas, generation, false));
    for number in 1..=2 {
        window.pump();
        assert!(presenter.wait_for_frame(std::time::Duration::from_secs(2)).unwrap());
        presenter.wait_slot(number).unwrap();
        convert(&mut display, &mut device, target.take(), generation, number, 40).unwrap();
        presenter.present(number).unwrap();
    }
    window.pump();
    assert!(presenter.wait_for_frame(std::time::Duration::from_secs(2)).unwrap());
    presenter.wait_slot(3).unwrap();
    convert(&mut display, &mut device, None, generation, 3, 40).unwrap();
    presenter.remove_device().unwrap();
    let lost = presenter.present(3).expect_err("the frame fails");
    assert_eq!(lost.kind, crate::ErrorKind::DeviceLost, "{}", lost.message);
    assert_eq!(presenter.wait_slot(4).expect_err("so does the next").kind, crate::ErrorKind::DeviceLost);
    drop(presenter);
    let mut presenter = create();
    let generation = handoff::next_generation();
    let mut target = Some(target_of(&window, &presenter, canvas, generation, true));
    for number in 1..=3 {
        window.pump();
        assert!(presenter.wait_for_frame(std::time::Duration::from_secs(2)).unwrap());
        presenter.wait_slot(number).unwrap();
        let value = 60 + number as u8 * 50;
        convert(&mut display, &mut device, target.take(), generation, number, value).unwrap();
        presenter.present(number).unwrap();
        let output = presenter.read_back(number).unwrap();
        let footprint = presenter.footprint();
        for y in [0, height / 2, height - 1] { for x in [0, width / 2, width - 1] {
            let at = footprint.row_offset(y) as usize + x as usize * 4;
            assert_eq!(&output[at..at + 4], &[value, value, value, 255], "frame {number} pixel ({x},{y})");
        } }
    }
    presenter.wait_copied(presenter.frames()).unwrap();
}

#[test]
#[ignore = "requires Mix AMD WDDM and its GPU gate"]
fn display_conversion_runs_while_the_graphics_queue_waits_in_its_ib() {
    use crate::amd::defs::cp_gfx11::pfp::{COPY_DATA as Copy, WAIT_REG_MEM as Wait};
    use crate::gpu::packets::PacketStream;
    use crate::ir::RegisterBank;
    use std::time::{Duration, Instant};
    let mut device = Device::open().unwrap();
    let isa = crate::gpu::target::host_target(device.identity());
    let mut label = device.allocate_kind(4096, MemoryKind::Readback).unwrap();
    label.fill(0).unwrap();
    let readback = device.allocate_kind(4096, MemoryKind::Readback).unwrap();
    let output = device.allocate_kind(256, MemoryKind::Readback).unwrap();
    // The graphics queue sets compute and PS user data, then waits in its IB until the CPU writes
    // the label, then reads the registers back. The label and the readback are not listed, so the
    // CPU reaches them while that submission is still queued.
    let registers = [(0x2e40u32, 0x1234_5678u32), (0x2e0c, 0x0bad_c0de), (0x2c0c, 0x7654_3210)];
    let mut guest = PacketStream::new();
    guest.context_control_no_shadowing().unwrap();
    for (register, value) in registers { guest.set_registers(RegisterBank::Shader, register - 0x2c00, &[value]).unwrap(); }
    let mut wait = [0; Wait::WORDS as usize];
    Wait::FUNCTION.set(&mut wait, Wait::enums::function::EQUAL_TO_THE_REFERENCE_VALUE);
    Wait::MEM_SPACE.set(&mut wait, Wait::enums::mem_space::MEMORY_SPACE);
    wait[2] = label.address() as u32; wait[3] = (label.address() >> 32) as u32; wait[4] = 1; wait[5] = u32::MAX;
    Wait::POLL_INTERVAL.set(&mut wait, 10);
    guest.raw_packet(Wait::OPCODE, 0, &wait[1..]).unwrap();
    for (index, (register, _)) in registers.into_iter().enumerate() {
        let address = readback.address() + index as u64 * 4;
        guest.raw_packet(Copy::OPCODE, 0, &[(Copy::enums::src_sel::MEM_MAPPED_REGISTER | Copy::enums::dst_sel::TC_L2 << 8 | 1 << 20),
            register, 0, address as u32, (address >> 32) as u32]).unwrap();
    }
    let waiting = device.queue_host(guest.words(), &[], crate::backend::wddm::SubmitLayout::Single).unwrap();
    let layout = KernelLayout { pitch: 1, log2_block_width: 0, log2_block_height: 0, log2_block_bytes: 2, xor: 0, masks: [0; 16], mode: 0 };
    let params = ConvertParams::new(&layout, 0, output.address(), 256, &Canvas::exact(1, 1).unwrap(), Some(0xffaabbcc)).unwrap();
    let mut display = NativeDisplay::new(&mut device, isa).unwrap();
    let serial = display.dispatch(&mut device, &[params], &[&output]).unwrap();
    let started = Instant::now();
    while device.completed_on(QueueKind::Driver) < serial {
        device.poll();
        // Release the waiter before the TDR delay if the conversion is stuck behind it.
        if started.elapsed() > Duration::from_millis(500) { break; }
        std::thread::yield_now();
    }
    let converted = device.completed_on(QueueKind::Driver) >= serial;
    device.poll();
    let graphics_was_waiting = device.completed() < waiting;
    label.write(0, &1u32.to_le_bytes()).unwrap();
    device.wait(waiting).unwrap();
    device.wait_on(QueueKind::Driver, serial).unwrap();
    assert!(graphics_was_waiting, "the graphics submission did not wait for the label");
    assert!(converted, "the display conversion waited behind the graphics queue's wait");
    assert_eq!(&output.read().unwrap()[..4], &0xffaabbccu32.to_le_bytes());
    let words: Vec<_> = readback.read().unwrap()[..12].chunks_exact(4).map(|word| u32::from_le_bytes(word.try_into().unwrap())).collect();
    assert_eq!(words, registers.map(|(_, value)| value));
}

/// Separates Driver conversion from the D3D12 DIRECT copy. The CPU always releases the
/// graphics gate after 350 ms, so diagnosing a non-preemptible wait cannot trigger a TDR.
#[test]
#[ignore = "diagnostic requiring native AMD WDDM and D3D12 queues"]
fn d3d12_copy_progress_while_native_graphics_waits() {
    use crate::amd::defs::cp_gfx11::pfp::WAIT_REG_MEM as Wait;
    use crate::gpu::packets::PacketStream;
    use std::time::{Duration, Instant};

    let mut device = Device::open().unwrap();
    let luid = (device.identity().luid_low, device.identity().luid_high);
    let mut config = PresenterConfig::new(64, 32);
    config.readback = true;
    let mut presenter = D3d12Presenter::create(Adapter::Luid(luid.0, luid.1),
        Output::Offscreen, SlotSource::Native, config).unwrap();
    let generation = handoff::next_generation();
    let target = NativeTarget { window: 0, generation, canvas: Canvas::exact(64, 32).unwrap(),
        footprint: presenter.footprint(),
        slots: presenter.slot_handles().into_iter().map(|h| NtHandle::duplicate(h as usize).unwrap()).collect(),
        ready: NtHandle::duplicate(presenter.ready_fence_handle() as usize).unwrap(),
        copied: NtHandle::duplicate(presenter.copy_fence_handle() as usize).unwrap(), replaces_lost: false };
    let isa = crate::gpu::target::host_target(device.identity());
    let mut display = NativeDisplay::new(&mut device, isa).unwrap();
    display.present(&mut device, Some(target), NativeFrame { generation, number: 1,
        buffer: None, plane: None }, None, &[]).unwrap();
    // Drain setup before the experiment; F_ready is already satisfied when D3D12 queues its copy.
    let ready_deadline = Instant::now() + Duration::from_secs(1);
    while presenter.ready() < 1 {
        assert!(Instant::now() < ready_deadline, "F_ready did not arrive");
        std::thread::yield_now();
    }
    let mut gate = device.allocate_kind(4096, MemoryKind::Readback).unwrap();
    gate.fill(0).unwrap();
    let mut commands = PacketStream::new();
    commands.context_control_no_shadowing().unwrap();
    commands.copy_timestamp(gate.address() + 8).unwrap();
    let mut wait = [0; Wait::WORDS as usize];
    Wait::FUNCTION.set(&mut wait, Wait::enums::function::EQUAL_TO_THE_REFERENCE_VALUE);
    Wait::MEM_SPACE.set(&mut wait, Wait::enums::mem_space::MEMORY_SPACE);
    wait[2] = gate.address() as u32;
    wait[3] = (gate.address() >> 32) as u32;
    wait[4] = 1;
    wait[5] = u32::MAX;
    Wait::POLL_INTERVAL.set(&mut wait, 10);
    commands.raw_packet(Wait::OPCODE, 0, &wait[1..]).unwrap();
    // Use the real guest submission path: graphics IB flags include NO_PREEMPTION.
    let mut image = commands.into_words();
    image.resize(image.len().next_multiple_of(8), crate::gpu::agc::NOP_PAD);
    let targets = device.share_targets(&[]).unwrap();
    let gate_cpu = gate.mapping().unwrap().0 as usize;
    let released = std::sync::atomic::AtomicBool::new(false);
    let began = Instant::now();
    std::thread::scope(|scope| {
        // Start the fuse before queuing graphics; scope joins it even when a later call panics.
        scope.spawn(|| {
            std::thread::sleep(Duration::from_millis(350));
            released.store(true, std::sync::atomic::Ordering::Release);
            // SAFETY: gate stays mapped outside this scope, including while unwinding.
            unsafe { std::sync::atomic::AtomicU32::from_ptr(gate_cpu as *mut u32) }
                .store(1, std::sync::atomic::Ordering::Release);
            eprintln!("D3D12_DIRECT_GATE released_at={:?}", began.elapsed());
        });
        let serial = device.queue_images_after(QueueKind::Graphics, &[], &[image], &targets).unwrap();
        // Confirm the ME reached the packet immediately before WAIT before queuing D3D12.
        // SAFETY: aligned readback memory stays mapped for the whole scope.
        let reached = unsafe { std::sync::atomic::AtomicU64::from_ptr((gate_cpu + 8) as *mut u64) };
        while reached.load(std::sync::atomic::Ordering::Acquire) == 0 {
            assert!(!released.load(std::sync::atomic::Ordering::Acquire), "graphics did not reach the gate before its fuse");
            std::thread::yield_now();
        }
        let was_waiting = device.sample_completed_on(QueueKind::Graphics).is_some_and(|n| n < serial);
        presenter.queue(1, false).unwrap();
        let mut completed_before_release = None;
        while !released.load(std::sync::atomic::Ordering::Acquire) {
            if presenter.copied() >= 1 && completed_before_release.is_none() {
                completed_before_release = Some(began.elapsed());
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        device.wait_on(QueueKind::Graphics, serial).unwrap();
        presenter.wait_copied(1).unwrap();
        eprintln!("D3D12_DIRECT_GATE graphics_reached=true graphics_waiting={was_waiting} copied_before_release={completed_before_release:?} total={:?}", began.elapsed());
        assert!(was_waiting, "graphics did not remain at the CPU gate");
    });
    assert_eq!(presenter.read_back(1).unwrap().len(), presenter.footprint().required_bytes() as usize);
}

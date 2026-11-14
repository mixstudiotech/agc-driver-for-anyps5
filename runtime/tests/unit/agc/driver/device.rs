use super::*;

#[test]
fn concurrent_submits_wait_for_their_own_acceptance() {
    let (tasks, incoming) = mpsc::sync_channel(QUEUE_DEPTH);
    let service = Arc::new(DeviceService {
        tasks,
        wake: None,
        thread: std::thread::current().id(),
        cached_windows: Arc::new(CachedWindows::new(0, 0)),
        quiesce: Arc::default(),
    });
    let (finished, completions) = mpsc::channel();
    let threads: Vec<_> = [0x1000, 0x2000].into_iter().map(|address| {
        let service = service.clone();
        let finished = finished.clone();
        std::thread::spawn(move || {
            finished.send((address, service.submit(0, address, 1))).unwrap();
        })
    }).collect();
    let first = incoming.recv_timeout(Duration::from_secs(5)).unwrap();
    let second = incoming.recv_timeout(Duration::from_secs(5)).unwrap();
    let Task::Submit { address: first_address, accepted: first_ack, .. } = first else { panic!("expected submission") };
    let Task::Submit { address: second_address, accepted: second_ack, .. } = second else { panic!("expected submission") };
    second_ack.send(()).unwrap();
    let (address, outcome) = completions.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(address, second_address);
    assert!(outcome.is_ok());
    assert!(matches!(completions.recv_timeout(Duration::from_millis(50)), Err(RecvTimeoutError::Timeout)));
    drop(first_ack);
    let (address, outcome) = completions.recv_timeout(Duration::from_secs(5)).unwrap();
    assert_eq!(address, first_address);
    assert_eq!(outcome.unwrap_err().code, result::SHUTDOWN);
    for thread in threads { thread.join().unwrap(); }
}

struct WakeEngine {
    wake: Arc<WakeEvent>,
    arm: Box<dyn FnMut() -> bool>,
}

impl Engine for WakeEngine {
    fn submit(&mut self, _: &Submission) -> Result<()> { Ok(()) }
    fn poll(&mut self) -> Result<()> { Ok(()) }
    fn busy(&self) -> bool { true }
    fn wake_event(&self) -> Option<Arc<WakeEvent>> { Some(self.wake.clone()) }
    fn arm_wake(&mut self) -> bool { (self.arm)() }
    fn release(&mut self, _: GuestRange, reply: SyncSender<bool>) { let _ = reply.send(false); }
    fn cached_windows(&self) -> Arc<CachedWindows> { Arc::new(CachedWindows::new(0, 0)) }
    fn rinse(&mut self, _: SyncSender<()>) -> Result<()> { Ok(()) }
    fn wait_idle(&mut self) -> Result<()> { Ok(()) }
    fn synchronize(&mut self) -> Result<()> { Ok(()) }
    fn adapter(&self) -> (u32, i32) { (0, 0) }
    fn close(&mut self) {}
    fn fail(&mut self, _: &Error) {}
    fn present(&mut self, _: Option<NativeTarget>, _: NativeFrame, reply: SyncSender<Result<()>>) -> Result<()> {
        let _ = reply.send(Ok(()));
        Ok(())
    }
    fn capture_overlay(&mut self, _: Option<DisplayBufferDesc>, reply: SyncSender<Result<()>>) -> Result<()> {
        let _ = reply.send(Ok(()));
        Ok(())
    }
}

fn wake_worker(wake: Arc<WakeEvent>, arm: impl FnMut() -> bool + 'static) -> Worker {
    Worker::new(Box::new(WakeEngine { wake, arm: Box::new(arm) }), Arc::default(), Arc::default())
}

#[test]
fn queued_input_has_priority_over_fence_registration() {
    let wake = Arc::new(WakeEvent::new().unwrap());
    let mut worker = wake_worker(wake.clone(), || panic!("queued input must be served first"));
    let (sender, tasks) = mpsc::sync_channel(1);
    let (reply, _) = mpsc::sync_channel(1);
    sender.send(Task::Stop { reply }).unwrap();
    let mut source = WakeSource::Channel;
    assert!(matches!(worker.receive(&tasks, Some(&wake), Duration::from_secs(5), &mut source, None), Ok(Task::Stop { .. })));
    assert_eq!(source, WakeSource::Channel);
}

#[test]
fn input_enqueued_during_registration_precedes_an_already_complete_fence() {
    let wake = Arc::new(WakeEvent::new().unwrap());
    let (sender, tasks) = mpsc::sync_channel(1);
    let mut worker = wake_worker(wake.clone(), move || {
        let (reply, _) = mpsc::sync_channel(1);
        sender.send(Task::Stop { reply }).unwrap();
        true
    });
    let mut source = WakeSource::Channel;
    assert!(matches!(worker.receive(&tasks, Some(&wake), Duration::from_secs(5), &mut source, None), Ok(Task::Stop { .. })));
}

#[test]
fn an_already_complete_front_is_polled_without_waiting() {
    let wake = Arc::new(WakeEvent::new().unwrap());
    let mut worker = wake_worker(wake.clone(), || true);
    let (_sender, tasks) = mpsc::sync_channel(1);
    let mut source = WakeSource::Channel;
    let start = Instant::now();
    assert!(matches!(worker.receive(&tasks, Some(&wake), Duration::from_secs(5), &mut source, None), Err(RecvTimeoutError::Timeout)));
    assert_eq!(source, WakeSource::Completed);
    assert!(start.elapsed() < Duration::from_secs(1));
}

#[test]
fn gpu_completion_wakes_without_a_task_or_poll_timeout() {
    let wake = Arc::new(WakeEvent::new().unwrap());
    let mut worker = wake_worker(wake.clone(), || false);
    let (_sender, tasks) = mpsc::sync_channel(1);
    let signal = wake.clone();
    let producer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(10));
        signal.signal();
    });
    let mut source = WakeSource::Channel;
    let start = Instant::now();
    assert!(matches!(worker.receive(&tasks, Some(&wake), Duration::from_secs(5), &mut source, None), Err(RecvTimeoutError::Timeout)));
    assert_eq!(source, WakeSource::Event);
    assert!(start.elapsed() < Duration::from_secs(1));
    producer.join().unwrap();
}

#[test]
fn a_new_guest_task_wakes_the_same_wait_as_a_gpu_completion() {
    let wake = Arc::new(WakeEvent::new().unwrap());
    let mut worker = wake_worker(wake.clone(), || false);
    let (sender, tasks) = mpsc::sync_channel(1);
    let service = DeviceService { tasks: sender, wake: Some(wake.clone()), thread: std::thread::current().id(), cached_windows: Arc::new(CachedWindows::new(0, 0)), quiesce: Arc::default() };
    let producer = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(10));
        let (reply, _) = mpsc::sync_channel(1);
        service.send(Task::Stop { reply }).unwrap();
    });
    let mut source = WakeSource::Channel;
    let start = Instant::now();
    assert!(matches!(worker.receive(&tasks, Some(&wake), Duration::from_secs(5), &mut source, None), Ok(Task::Stop { .. })));
    assert!(start.elapsed() < Duration::from_secs(1));
    producer.join().unwrap();
}

#[test]
fn external_dependencies_keep_a_bounded_sleep_without_spinning() {
    let wake = Arc::new(WakeEvent::new().unwrap());
    let mut worker = wake_worker(wake.clone(), || false);
    let (_sender, tasks) = mpsc::sync_channel(1);
    let mut source = WakeSource::Channel;
    let start = Instant::now();
    assert!(matches!(worker.receive(&tasks, Some(&wake), Duration::from_millis(5), &mut source, None), Err(RecvTimeoutError::Timeout)));
    assert_eq!(source, WakeSource::Timeout);
    assert!(start.elapsed() >= Duration::from_millis(4));
}

#[test]
fn engines_without_an_event_retain_channel_timeout_semantics() {
    let wake = Arc::new(WakeEvent::new().unwrap());
    let mut worker = wake_worker(wake, || panic!("non-event engine must not arm GPU waits"));
    let (_sender, tasks) = mpsc::sync_channel(1);
    let mut source = WakeSource::Channel;
    assert!(matches!(worker.receive(&tasks, None, Duration::from_millis(1), &mut source, None), Err(RecvTimeoutError::Timeout)));
    assert_eq!(source, WakeSource::Timeout);
}

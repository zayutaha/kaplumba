//! Single-thread owner for non-Send Metal/model state.
//!
//! The factory runs after the dedicated thread starts. It must construct the
//! model, tokenizer, and executor there; only plain request/event/status values
//! cross the worker boundary.

use kaplumba_chat_protocol::ModelStatus;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, RecvError, SyncSender, TryRecvError, TrySendError};
use std::sync::{Arc, Mutex, RwLock};
use std::thread::{self, JoinHandle};
use thiserror::Error;

const RUN_QUEUE_CAPACITY: usize = 1;
const EVENT_QUEUE_CAPACITY: usize = 16;

#[derive(Debug, Clone, PartialEq, Eq, Error)]
pub enum WorkerError {
    #[error("the model worker is busy")]
    Busy,
    #[error("the model worker has stopped")]
    Stopped,
    #[error("the model is still loading")]
    Loading,
    #[error("the run was cancelled")]
    Cancelled,
    #[error("the run's client is too slow to receive output")]
    SlowConsumer,
    #[error("model worker failed: {0}")]
    Model(String),
}

/// Implemented by the object created and retained on the owner thread.
/// This trait intentionally has no `Send` bound: Metal handles stay on that
/// thread. The factory itself is `Send`, and produces this object inside it.
pub trait EngineExecutor<Request, Event, Response>: 'static {
    fn execute(
        &mut self,
        request: Request,
        cancelled: &AtomicBool,
        emit: &mut dyn FnMut(Event) -> Result<(), WorkerError>,
    ) -> Result<Response, WorkerError>;
}

struct RunMessage<Request, Event, Response> {
    request: Request,
    cancelled: Arc<AtomicBool>,
    events: SyncSender<Event>,
    done: SyncSender<Result<Response, WorkerError>>,
}

enum Message<Request, Event, Response> {
    Run(RunMessage<Request, Event, Response>),
    Shutdown,
}

/// Cloneable status view. It carries DTOs only; no model/Metal object crosses
/// the worker boundary.
#[derive(Clone)]
pub struct WorkerStatus(Arc<RwLock<Result<ModelStatus, String>>>);

impl WorkerStatus {
    pub fn snapshot(&self) -> Result<ModelStatus, String> {
        self.0
            .read()
            .map_err(|_| "model status lock poisoned".to_string())?
            .clone()
    }
}

pub struct EngineWorker<Request: Send + 'static, Event: Send + 'static, Response: Send + 'static> {
    sender: SyncSender<Message<Request, Event, Response>>,
    status: WorkerStatus,
    active: Arc<AtomicBool>,
    active_cancel: Arc<Mutex<Option<Arc<AtomicBool>>>>,
    thread: Option<JoinHandle<()>>,
}

impl<Request, Event, Response> EngineWorker<Request, Event, Response>
where
    Request: Send + 'static,
    Event: Send + 'static,
    Response: Send + 'static,
{
    /// Start a dedicated owner thread. `factory` runs on that thread, so it is
    /// the right place to load TextModel and GemmaTokenizer.
    pub fn start<F>(factory: F) -> Self
    where
        F: FnOnce() -> Result<
                (
                    Box<dyn EngineExecutor<Request, Event, Response>>,
                    ModelStatus,
                ),
                String,
            > + Send
            + 'static,
    {
        let (sender, receiver) = mpsc::sync_channel(RUN_QUEUE_CAPACITY);
        let status = WorkerStatus(Arc::new(RwLock::new(Err("model is loading".into()))));
        let status_for_thread = status.clone();
        let active = Arc::new(AtomicBool::new(false));
        let active_for_thread = active.clone();
        let active_cancel = Arc::new(Mutex::new(None));
        let cancel_for_thread = active_cancel.clone();
        let thread = thread::Builder::new()
            .name("kaplumba-model-owner".into())
            .spawn(move || {
                let created = factory();
                let mut executor = match created {
                    Ok((executor, capabilities)) => {
                        if let Ok(mut state) = status_for_thread.0.write() {
                            *state = Ok(capabilities);
                        }
                        executor
                    }
                    Err(error) => {
                        if let Ok(mut state) = status_for_thread.0.write() {
                            *state = Err(error);
                        }
                        return;
                    }
                };

                while let Ok(message) = receiver.recv() {
                    match message {
                        Message::Shutdown => break,
                        Message::Run(run) => {
                            let result = if run.cancelled.load(Ordering::Acquire) {
                                Err(WorkerError::Cancelled)
                            } else {
                                let mut emit = |event| match run.events.try_send(event) {
                                    Ok(()) => Ok(()),
                                    Err(TrySendError::Full(_)) => {
                                        run.cancelled.store(true, Ordering::Release);
                                        Err(WorkerError::SlowConsumer)
                                    }
                                    Err(TrySendError::Disconnected(_)) => {
                                        run.cancelled.store(true, Ordering::Release);
                                        Err(WorkerError::Cancelled)
                                    }
                                };
                                executor.execute(run.request, &run.cancelled, &mut emit)
                            };
                            let _ = run.done.send(result);
                            if let Ok(mut cancel) = cancel_for_thread.lock() {
                                *cancel = None;
                            }
                            active_for_thread.store(false, Ordering::Release);
                        }
                    }
                }
            })
            .expect("failed to spawn model owner thread");
        Self {
            sender,
            status,
            active,
            active_cancel,
            thread: Some(thread),
        }
    }

    pub fn status(&self) -> WorkerStatus {
        self.status.clone()
    }

    pub fn is_busy(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    /// Admit one run. A second tab/request gets Busy immediately; no queue is
    /// formed. The bounded event receiver cancels execution on slow consumers.
    pub fn submit(&self, request: Request) -> Result<RunHandle<Event, Response>, WorkerError> {
        match self.status.snapshot() {
            Ok(status) if status.state == kaplumba_chat_protocol::ModelState::Ready => {}
            Ok(_) => return Err(WorkerError::Busy),
            Err(message) if message == "model is loading" => return Err(WorkerError::Loading),
            Err(message) => return Err(WorkerError::Model(message)),
        }
        if self
            .active
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            return Err(WorkerError::Busy);
        }
        let cancelled = Arc::new(AtomicBool::new(false));
        if let Ok(mut active_cancel) = self.active_cancel.lock() {
            *active_cancel = Some(cancelled.clone());
        }
        let (event_tx, events) = mpsc::sync_channel(EVENT_QUEUE_CAPACITY);
        let (done_tx, done) = mpsc::sync_channel(1);
        let message = Message::Run(RunMessage {
            request,
            cancelled: cancelled.clone(),
            events: event_tx,
            done: done_tx,
        });
        match self.sender.try_send(message) {
            Ok(()) => Ok(RunHandle {
                events,
                done,
                cancelled,
                finished: false,
            }),
            Err(TrySendError::Full(_)) => {
                if let Ok(mut active_cancel) = self.active_cancel.lock() {
                    *active_cancel = None;
                }
                self.active.store(false, Ordering::Release);
                Err(WorkerError::Busy)
            }
            Err(TrySendError::Disconnected(_)) => {
                if let Ok(mut active_cancel) = self.active_cancel.lock() {
                    *active_cancel = None;
                }
                self.active.store(false, Ordering::Release);
                Err(WorkerError::Stopped)
            }
        }
    }

    pub fn shutdown(mut self) {
        self.stop_and_join();
    }

    fn stop_and_join(&mut self) {
        if let Ok(cancel) = self.active_cancel.lock()
            && let Some(cancel) = cancel.as_ref()
        {
            cancel.store(true, Ordering::Release);
        }
        let _ = self.sender.send(Message::Shutdown);
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

impl<Request: Send + 'static, Event: Send + 'static, Response: Send + 'static> Drop
    for EngineWorker<Request, Event, Response>
{
    fn drop(&mut self) {
        if let Ok(cancel) = self.active_cancel.lock()
            && let Some(cancel) = cancel.as_ref()
        {
            cancel.store(true, Ordering::Release);
        }
        // Destruction must not block behind a full queue or in-flight model
        // work. The disconnected sender makes the owner exit after draining
        // already-admitted work; explicit `shutdown` remains the join point.
        let _ = self.sender.try_send(Message::Shutdown);
        self.thread.take();
    }
}

pub struct RunHandle<Event, Response> {
    events: Receiver<Event>,
    done: Receiver<Result<Response, WorkerError>>,
    cancelled: Arc<AtomicBool>,
    finished: bool,
}

impl<Event, Response> RunHandle<Event, Response> {
    pub fn recv_event(&self) -> Result<Event, RecvError> {
        self.events.recv()
    }

    pub fn try_recv_event(&self) -> Result<Event, TryRecvError> {
        self.events.try_recv()
    }

    pub fn cancel(&self) {
        self.cancelled.store(true, Ordering::Release);
    }

    pub fn control(&self) -> RunControl {
        RunControl(self.cancelled.clone())
    }

    pub fn finish(mut self) -> Result<Response, WorkerError> {
        let result = self.done.recv().unwrap_or(Err(WorkerError::Stopped));
        self.finished = true;
        result
    }
}

#[derive(Clone)]
pub struct RunControl(Arc<AtomicBool>);

impl RunControl {
    pub fn cancel(&self) {
        self.0.store(true, Ordering::Release);
    }
}

impl<Event, Response> Drop for RunHandle<Event, Response> {
    fn drop(&mut self) {
        if !self.finished {
            self.cancelled.store(true, Ordering::Release);
        }
    }
}

/// Real model bundle. It is constructed inside the owner factory and remains
/// there; future run handling borrows it locally to create `ChatSession`.
pub struct KaplumbaModelOwner {
    pub model: kaplumba_engine::model::TextModel,
    pub tokenizer: kaplumba_engine::tokenizer::GemmaTokenizer,
    pub model_path: PathBuf,
}

impl KaplumbaModelOwner {
    pub fn load(model_path: impl AsRef<Path>) -> Result<Self, String> {
        let model_path = model_path.as_ref().to_path_buf();
        let model = kaplumba_engine::model::TextModel::load_from_dir(&model_path)
            .map_err(|error| error.to_string())?;
        let tokenizer = kaplumba_engine::tokenizer::GemmaTokenizer::from_model_dir(&model_path)
            .map_err(|error| error.to_string())?;
        Ok(Self {
            model,
            tokenizer,
            model_path,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kaplumba_chat_protocol::ModelState;
    use std::sync::mpsc;
    use std::time::Duration;

    fn model_status(state: ModelState) -> ModelStatus {
        ModelStatus {
            model_name: "test-model".into(),
            model_fingerprint: "model-fingerprint".into(),
            state,
            context_limit: 8192,
            top_k_limit: 64,
            active_run_id: None,
        }
    }

    struct ThreadCheckingExecutor {
        owner_thread: thread::ThreadId,
    }

    impl EngineExecutor<(), u32, thread::ThreadId> for ThreadCheckingExecutor {
        fn execute(
            &mut self,
            (): (),
            cancelled: &AtomicBool,
            emit: &mut dyn FnMut(u32) -> Result<(), WorkerError>,
        ) -> Result<thread::ThreadId, WorkerError> {
            if cancelled.load(Ordering::Acquire) {
                return Err(WorkerError::Cancelled);
            }
            emit(7)?;
            assert_eq!(thread::current().id(), self.owner_thread);
            Ok(self.owner_thread)
        }
    }

    fn ready_worker() -> EngineWorker<(), u32, thread::ThreadId> {
        EngineWorker::start(|| {
            let owner_thread = thread::current().id();
            Ok((
                Box::new(ThreadCheckingExecutor { owner_thread }),
                model_status(ModelState::Ready),
            ))
        })
    }

    fn wait_for_status<Request: Send + 'static, Event: Send + 'static, Response: Send + 'static>(
        worker: &EngineWorker<Request, Event, Response>,
    ) {
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        loop {
            if worker.status().snapshot().is_ok() || std::time::Instant::now() >= deadline {
                return;
            }
            thread::yield_now();
        }
    }

    #[test]
    fn factory_and_executor_run_on_the_dedicated_owner_thread() {
        let caller = thread::current().id();
        let worker = ready_worker();
        wait_for_status(&worker);
        let status = worker.status().snapshot().unwrap();
        assert_eq!(status.state, ModelState::Ready);
        let run = worker.submit(()).unwrap();
        assert_eq!(run.recv_event().unwrap(), 7);
        assert_ne!(run.finish().unwrap(), caller);
        worker.shutdown();
    }

    struct BlockingExecutor {
        release: Receiver<()>,
        entered: SyncSender<()>,
    }

    impl EngineExecutor<(), (), ()> for BlockingExecutor {
        fn execute(
            &mut self,
            (): (),
            cancelled: &AtomicBool,
            _: &mut dyn FnMut(()) -> Result<(), WorkerError>,
        ) -> Result<(), WorkerError> {
            let _ = self.entered.send(());
            let _ = self.release.recv();
            if cancelled.load(Ordering::Acquire) {
                Err(WorkerError::Cancelled)
            } else {
                Ok(())
            }
        }
    }

    #[test]
    fn only_one_run_is_admitted_and_cancel_is_visible_to_the_owner() {
        let (release_tx, release_rx) = mpsc::channel();
        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let worker = EngineWorker::start(move || {
            Ok((
                Box::new(BlockingExecutor {
                    release: release_rx,
                    entered: entered_tx,
                }),
                model_status(ModelState::Ready),
            ))
        });
        wait_for_status(&worker);
        let run = worker.submit(()).unwrap();
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        assert!(matches!(worker.submit(()), Err(WorkerError::Busy)));
        run.cancel();
        release_tx.send(()).unwrap();
        assert_eq!(run.finish(), Err(WorkerError::Cancelled));
        worker.shutdown();
    }

    struct FloodExecutor;

    impl EngineExecutor<(), usize, usize> for FloodExecutor {
        fn execute(
            &mut self,
            (): (),
            _: &AtomicBool,
            emit: &mut dyn FnMut(usize) -> Result<(), WorkerError>,
        ) -> Result<usize, WorkerError> {
            for index in 0..EVENT_QUEUE_CAPACITY + 2 {
                emit(index)?;
            }
            Ok(EVENT_QUEUE_CAPACITY + 2)
        }
    }

    #[test]
    fn bounded_output_cancels_a_slow_consumer_without_dropping_silently() {
        let worker =
            EngineWorker::start(|| Ok((Box::new(FloodExecutor), model_status(ModelState::Ready))));
        wait_for_status(&worker);
        let run = worker.submit(()).unwrap();
        assert_eq!(run.finish(), Err(WorkerError::SlowConsumer));
        worker.shutdown();
    }

    #[test]
    fn startup_failure_is_reported_and_future_submits_are_rejected() {
        let worker: EngineWorker<(), (), ()> = EngineWorker::start(|| Err("bad model".into()));
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while worker.status().snapshot() == Err("model is loading".into())
            && std::time::Instant::now() < deadline
        {
            thread::yield_now();
        }
        assert_eq!(worker.status().snapshot(), Err("bad model".into()));
        assert!(matches!(
            worker.submit(()),
            Err(WorkerError::Model(message)) if message == "bad model"
        ));
        worker.shutdown();
    }

    #[test]
    fn loading_model_rejects_run_admission_until_factory_is_ready() {
        let (release_tx, release_rx) = mpsc::channel();
        let worker = EngineWorker::start(move || {
            release_rx.recv().unwrap();
            Ok((
                Box::new(ThreadCheckingExecutor {
                    owner_thread: thread::current().id(),
                }),
                model_status(ModelState::Ready),
            ))
        });
        assert_eq!(worker.submit(()).err(), Some(WorkerError::Loading));
        release_tx.send(()).unwrap();
        wait_for_status(&worker);
        assert!(worker.submit(()).is_ok());
        worker.shutdown();
    }

    #[test]
    fn dropping_a_run_requests_cancellation() {
        let (release_tx, release_rx) = mpsc::channel();
        let (entered_tx, entered_rx) = mpsc::sync_channel(1);
        let worker = EngineWorker::start(move || {
            Ok((
                Box::new(BlockingExecutor {
                    release: release_rx,
                    entered: entered_tx,
                }),
                model_status(ModelState::Ready),
            ))
        });
        wait_for_status(&worker);
        let run = worker.submit(()).unwrap();
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        drop(run);
        release_tx.send(()).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(2);
        while worker.active.load(Ordering::Acquire) && std::time::Instant::now() < deadline {
            thread::yield_now();
        }
        assert!(!worker.active.load(Ordering::Acquire));
        let second = worker.submit(()).unwrap();
        entered_rx.recv_timeout(Duration::from_secs(2)).unwrap();
        release_tx.send(()).unwrap();
        assert_eq!(second.finish(), Ok(()));
        worker.shutdown();
    }
}

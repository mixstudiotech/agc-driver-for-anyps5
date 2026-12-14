//! The device's services (PLAN.html §11, §12): the DisplayService hands the flips the GPU wrote
//! into the display slots to VideoOut and frees the buffers VideoOut has read; the EventService
//! polls the queue-specific words published by executed end-of-pipe packets.

pub mod display;
pub mod events;

//! KWI-48 scratch (never committed): the `GPack` byte layout the GPU obs/reward kernels read
//! (RocketGPU/rust/shim/kwi48/k48_pack.h), written from a GameState for the parity dump.
use rlgymppo_utils::rlgym::GameState;
use rlgymppo_utils::rocketsim::{ArenaEvent, Team};

/// Bytes of one packed env (must equal `sizeof(GPack)`).
pub const PACK_BYTES: usize = 8 + 8 + 36 + 34 * 4 + 34 * 4 * 4 + 6 * CAR_BYTES + 4;
pub const CAR_BYTES: usize = 44 * 4;

fn f(o: &mut Vec<u8>, x: f32) {
    o.extend_from_slice(&x.to_le_bytes());
}
fn u(o: &mut Vec<u8>, x: u32) {
    o.extend_from_slice(&x.to_le_bytes());
}

/// `tick_resets`: the step's per-tick flip reset verdicts (empty = none known).
#[must_use]
pub fn pack(gs: &GameState, tick_resets: &[bool]) -> Vec<u8> {
    let mut o = Vec::with_capacity(PACK_BYTES);
    o.extend_from_slice(&gs.tick_count.to_le_bytes());
    u(&mut o, gs.cars.len() as u32);
    let floor = gs.events.iter().any(|e| matches!(e, ArenaEvent::BallHitWorld(i) if i.contact_normal.z > 0.9));
    u(&mut o, u32::from(floor));
    let b = &gs.ball;
    for v in [b.pos, b.vel, b.ang_vel] {
        f(&mut o, v.x);
        f(&mut o, v.y);
        f(&mut o, v.z);
    }
    // pads in RocketSim order: cooldown, then pos xyz + is_big (static, but cheap to carry)
    for k in 0..34 {
        f(&mut o, gs.boost_pads.get(k).map_or(0.0, |p| p.1.cooldown));
    }
    for k in 0..34 {
        let (p, big) = gs.boost_pads.get(k).map_or((Default::default(), false), |p| (p.0.pos, p.0.is_big));
        f(&mut o, p.x);
        f(&mut o, p.y);
        f(&mut o, p.z);
        f(&mut o, f32::from(u8::from(big)));
    }
    for slot in 0..6 {
        let Some((info, c)) = gs.cars.get(slot) else {
            o.extend_from_slice(&[0u8; CAR_BYTES]);
            continue;
        };
        let r = c.phys.rot_mat;
        for v in [c.phys.pos, c.phys.vel, c.phys.ang_vel, r.x_axis, r.y_axis, r.z_axis] {
            f(&mut o, v.x);
            f(&mut o, v.y);
            f(&mut o, v.z);
        }
        for x in [c.boost, c.demo_respawn_timer, c.handbrake_val, c.boosting_time, c.air_time_since_jump, c.flip_time, c.bump_cooldown_timer] {
            f(&mut o, x);
        }
        let k = &c.controls;
        for x in [k.throttle, k.steer, k.pitch, k.yaw, k.roll, f32::from(k.jump), f32::from(k.boost), f32::from(k.handbrake)] {
            f(&mut o, x);
        }
        let wheels = c.wheels_with_contact();
        let mask = wheels.iter().enumerate().fold(0u32, |m, (w, h)| m | (u32::from(h.is_some()) << w));
        let touches = gs.events.iter().filter(|e| matches!(e, ArenaEvent::CarHitBall(h) if h.car_idx == info.idx)).count() as u32;
        let victim = c
            .bump_cooldown_victim
            .filter(|_| c.bump_cooldown_timer > 0.0)
            .and_then(|idx| gs.cars.iter().position(|(i, _)| i.idx == idx))
            .map_or(u32::MAX, |p| p as u32);
        for x in [
            u32::from(info.team == Team::Orange),
            mask,
            u32::from(crate::resets::wheel_contacts(c).0),
            u32::from(c.has_jumped),
            u32::from(c.has_flipped),
            u32::from(c.has_double_jumped),
            u32::from(c.is_jumping),
            u32::from(c.is_supersonic),
            touches,
            if tick_resets.len() == gs.cars.len() { u32::from(tick_resets[slot]) } else { 2 },
            victim,
        ] {
            u(&mut o, x);
        }
    }
    u(&mut o, 0); // pad to the 8-byte struct alignment
    assert_eq!(o.len(), PACK_BYTES, "kwi48 pack layout");
    o
}

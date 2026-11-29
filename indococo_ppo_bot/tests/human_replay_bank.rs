//! KWI-36: a human pre-goal bank (tools/replay_banks/extract_pregoal.py, ICSN v1)
//! loads through the existing `Replay` setter and survives RocketSim.
//! Needs `KWI36_BANK_DIR` with `human_pregoal_{2v2,3v3}.f32`; skips otherwise.
use indococo_bot::env::SharedInfo;
use indococo_bot::setters::{Replay, parse_snapshot_bytes};
use rlgymppo_utils::rlgym::StateSetter;
use rlgymppo_utils::rocketsim::{self, Arena, CarBodyConfig, GameMode, Team};

fn arena(per_team: usize) -> Arena {
    rocketsim::init(
        concat!(env!("CARGO_MANIFEST_DIR"), "/../collision_meshes"),
        true,
    )
    .expect("meshes");
    let mut a = Arena::new(GameMode::Soccar);
    for _ in 0..per_team {
        a.add_car(Team::Blue, CarBodyConfig::OCTANE);
        a.add_car(Team::Orange, CarBodyConfig::OCTANE);
    }
    a
}

#[test]
fn human_pregoal_bank_is_sane() {
    let Ok(dir) = std::env::var("KWI36_BANK_DIR") else {
        eprintln!("KWI36_BANK_DIR unset, skip");
        return;
    };
    for per_team in [2usize, 3] {
        let path = format!("{dir}/human_pregoal_{per_team}v{per_team}.f32");
        let bank = parse_snapshot_bytes(&std::fs::read(&path).expect("bank")).expect("ICSN");
        assert_eq!(bank.cars, per_team * 2);
        let mut setter = Replay {
            paths: [(per_team.to_string(), path.clone())].into(),
            pos_noise: 0.0,
            vel_noise: 0.0,
            ..Replay::default()
        };
        let mut si = SharedInfo::from(36u64);
        let mut a = arena(per_team);
        let (n, mut jumps, mut goals) = (400, 0, 0);
        for _ in 0..n {
            setter.apply(&mut a, &mut si);
            let before: Vec<_> = (0..a.num_cars()).map(|i| a.get_car_state(i).phys).collect();
            for _ in 0..8 {
                a.step_tick();
            }
            // shortcut: a car spawned inside geometry gets shoved; flag >150 uu off ballistic over 8 ticks
            for (i, p) in before.iter().enumerate() {
                let now = a.get_car_state(i).phys.pos;
                assert!(now.is_finite(), "NaN car");
                let pred = p.pos + p.vel * (8.0 / 120.0);
                if (now - pred).length() > 150.0 {
                    jumps += 1;
                }
            }
            // zero-input rollout to 10 s: how often the ball still ends up in a net
            for _ in 0..1192 {
                a.step_tick();
                if a.get_ball_state().phys.pos.y.abs() > 5215.0 {
                    goals += 1;
                    break;
                }
            }
        }
        let cars = n * per_team * 2;
        eprintln!(
            "{per_team}v{per_team}: records {} spawn-shoves {jumps}/{cars} ({:.2}%) zero-input goals<=10s {goals}/{n}",
            bank.n_records(),
            100.0 * jumps as f64 / cars as f64
        );
        assert!(
            (jumps as f64) < 0.02 * cars as f64,
            "too many cars spawned inside geometry"
        );
    }
}

use serde::{Deserialize, Serialize};

/// Produced fluid phase.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    Oil,
    Gas,
    Water,
}

impl Phase {
    pub fn name(&self) -> &'static str {
        match self {
            Phase::Oil => "oil",
            Phase::Gas => "gas",
            Phase::Water => "water",
        }
    }
}

/// Per-phase optional values (prices, yields, forecasts). Replaces the
/// Python `dict[str, float]` phase maps.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct PhaseMap<T> {
    pub oil: Option<T>,
    pub gas: Option<T>,
    pub water: Option<T>,
}

// Manual impl: `derive(Default)` would needlessly require `T: Default`
// even though every field is an Option.
impl<T> Default for PhaseMap<T> {
    fn default() -> Self {
        Self {
            oil: None,
            gas: None,
            water: None,
        }
    }
}

impl<T> PhaseMap<T> {
    pub fn get(&self, phase: Phase) -> Option<&T> {
        match phase {
            Phase::Oil => self.oil.as_ref(),
            Phase::Gas => self.gas.as_ref(),
            Phase::Water => self.water.as_ref(),
        }
    }

    pub fn set(&mut self, phase: Phase, value: T) {
        match phase {
            Phase::Oil => self.oil = Some(value),
            Phase::Gas => self.gas = Some(value),
            Phase::Water => self.water = Some(value),
        }
    }
}

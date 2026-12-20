using Test
using Surferbot

# Test battery for the moving-raft solver (see docs/moving_raft/design.md).
# Every entry is @test_broken until the solver exists: an undefined name counts as broken, and
# an entry that starts to pass errors, which forces the placeholder to be replaced by a real test.

const _TESTS = [
    "null: no loads gives zero response and U = 0",
    "tethered limit: U -> 0 reproduces flexible_solver",
    "Doppler consistency of free waves",
    "mirror covariance and zero thrust for a symmetric raft at U = 0",
    "energy balance and nu -> 0 convergence",
    "thrust identity against the momentum-flux integral",
    "internal motor: zero mean horizontal force",
    "rigid-raft limit (EI -> infinity)",
    "hydrostatic limit (omega -> 0)",
    "far-field wavenumbers match viscous-corrected roots",
    "independence of the truncation ell",
    "scaling: linear response, quadratic mean thrust",
    "motor orbit limits and rotation reversal",
    "surge transfer function",
    "self-propelled speed root and reversal",
    "dimensional invariance",
]

@testset "Moving raft battery" begin
    for name in _TESTS
        @testset "$name" begin
            @test_broken Surferbot.moving_raft_solve(Surferbot.MovingRaftParams()) isa Any
        end
    end
end

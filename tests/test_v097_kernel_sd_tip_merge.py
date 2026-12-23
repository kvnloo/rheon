import numpy as np
from rheon.tpt import partition_tips_by_prior


def test_heat_kernel_convolution_sd_tip_separation():
    """
    Two genuine potential modes separated by 2.0 * sqrt(eps_a + eps_b) exceed one combined
    heat-kernel standard deviation sqrt(2 * (eps_a + eps_b)) and remain distinct, while modes
    inside one combined kernel SD are merged.
    """
    Mc = 21
    coords = np.linspace(0.0, 2.0, Mc, dtype=np.float64)
    D_geo = np.abs(coords[:, None] - coords[None, :])
    edge_mask = np.abs(np.arange(Mc)[:, None] - np.arange(Mc)[None, :]) == 1
    P1 = np.zeros((Mc, Mc), dtype=np.float64)
    for i in range(Mc):
        nb = np.where(edge_mask[i])[0]
        P1[i, i] = 0.5
        P1[i, nb] = 0.5 / len(nb)
    eps_c = np.full(Mc, 0.5, dtype=np.float64)

    # Smooth V-shaped potential: source at midpoint 10, two distinct sinks at 0 and 20
    # D_geo[0, 20] = 2.0 > sqrt(2 * (0.5 + 0.5)) = sqrt(2) ~= 1.414, while < 3.0 * sqrt(1.0) = 3.0.
    phi_vel = np.abs(coords - 1.0) * 2.0
    phi_vel[0] += 0.1
    omega_ext = np.zeros((Mc, Mc), dtype=np.float64)
    for i in range(10, 0, -1):
        omega_ext[i, i - 1] = 1.0
    for i in range(10, 20):
        omega_ext[i, i + 1] = 1.0
    omega_ext = omega_ext - omega_ext.T

    rts, snk, _ = partition_tips_by_prior(
        [0, 20], D_geo, P1, False, np.zeros(Mc, dtype=bool),
        omega_ext=omega_ext, phi_vel=phi_vel,
        eps_c=eps_c, edge_mask=edge_mask,
    )
    assert rts == [10]
    assert sorted(snk) == [0, 20], f"Expected both sinks [0, 20] at 2.0*sqrt(eps_a+eps_b), got {snk}"

    # When eps is raised so D_geo[0, 20] = 2.0 < sqrt(2 * (1.5 + 1.5)) = sqrt(6) ~= 2.45, they merge
    eps_wide = np.full(Mc, 1.5, dtype=np.float64)
    _, snk_wide, _ = partition_tips_by_prior(
        [0, 20], D_geo, P1, False, np.zeros(Mc, dtype=bool),
        omega_ext=omega_ext, phi_vel=phi_vel,
        eps_c=eps_wide, edge_mask=edge_mask,
    )
    assert snk_wide == [0], f"Expected merged sink [0] inside 1 combined kernel SD, got {snk_wide}"

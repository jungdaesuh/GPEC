module GPECIMASddExt

import IMASdd
import GeneralizedPerturbedEquilibrium as GPEC
import GeneralizedPerturbedEquilibrium.Equilibrium: EquilibriumConfig, PlasmaEquilibrium, read_imas, run_input

GPEC._validate_imas_dd(dd::IMASdd.dd) = dd

function GPEC.Equilibrium.run_input(eq_config::EquilibriumConfig, dd::IMASdd.dd)
    eq_config.eq_type == "imas" || error("an IMASdd.dd source needs eq_type=\"imas\", not \"$(eq_config.eq_type)\"")
    return read_imas(eq_config, dd)
end

function GPEC.Equilibrium.PlasmaEquilibrium(dd::IMASdd.dd; kwargs...)
    return PlasmaEquilibrium(EquilibriumConfig(; eq_type="imas", kwargs...), dd)
end

end

"""
The simulated hospital ward and the model that reads it (Sections 2.2 to 2.6 of the paper).

  time_of_day_world   the ward: hidden time, four clocks on one server, daylight, cortisol, temperature, and the faults
  interventions       moving one clock, one source, or time itself
  time_of_day_pfn     WardPFN, the transformer that reads a whole ward and returns a distribution over the hour
  world3              the ward in which any one source can shift (Section 2.5, "Removing the trusted reference")
  kidney_world, kidney_time   Appendix C
  ward_recovery       Appendices D and E
"""

"""Builds the single Midterm report by running the three question scripts and stitching their sections together."""
import os
import sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE)); sys.path.insert(0, HERE)
from report_util import Report

import q1_simpy_router_chain as q1
import q2_mesa_adaptive_routing as q2
import q3_predictive_routing as q3

r = Report("Midterm Project: Network Simulation and Predictive Optimization", date="November 2026")
r.p("This midterm has three parts that build on each other: a discrete-event simulation of a router chain with SimPy, an agent-based "
    "model of adaptive routing with Mesa, and a machine-learning forecaster that drives routing decisions with scikit-learn. All three use "
    "simulated traffic generated with a fixed random seed so every result in this report can be reproduced by running the attached scripts.")
r.ul(["<b>q1_simpy_router_chain.py</b>: three routers in a chain, latency and throughput versus load.",
      "<b>q2_mesa_adaptive_routing.py</b>: six router agents and four user agents, congestion with and without adaptive rerouting.",
      "<b>q3_predictive_routing.py</b>: regression forecaster plus a predictive routing controller, compared with static and reactive policies."])
q1.write_section(r); r.pagebreak()
q2.write_section(r); r.pagebreak()
q3.write_section(r)
r.h2("Overall reflection")
r.p("The three questions show three different ways to study the same problem of congestion. SimPy landed within about 9% of the "
    "queueing-theory value in one 60-second run that started empty, and showed how latency explodes near the bottleneck's capacity. Mesa made it easy to give each "
    "router its own rule and watch a network-wide behaviour (load balancing) emerge from those rules. The "
    "scikit-learn forecaster added foresight: because the regression could predict the next hour within a few Mbps, a controller that acts "
    "on the forecast dropped less traffic than a purely reactive one, although the reactive one kept the link under its 85% target more often. Put together, simulation gives a safe place "
    "to test a policy and machine learning gives the policy a view of the near future, which is the basis of a self-optimizing network.")
r.h2("Citations and tools")
r.ul(["SimPy 4.1 documentation, https://simpy.readthedocs.io/",
      "Mesa 2.4 documentation (Project Mesa), https://mesa.readthedocs.io/",
      "scikit-learn 1.4 documentation, https://scikit-learn.org/stable/",
      "Kleinrock, L. (1975). <i>Queueing Systems, Volume 1: Theory</i>. Wiley. (M/M/1 result W = 1/(μ − λ) used to check Question 1.)"])
r.pagebreak()
r.h2("Program output")
for name, m in (("Question 1", q1), ("Question 2", q2), ("Question 3", q3)):
    r.h3(name); r.pre(m.log.getvalue())
for m in (q1, q2, q3):
    r.code_file(m.__file__, f"Appendix: {os.path.basename(m.__file__)}")
r.save(os.path.join(HERE, "Midterm_Report.html"))
print("midterm report written")

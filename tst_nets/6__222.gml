graph [
  network_code "6__222"
  node [
    id 0
    label "s2"
    bipartite "species"
  ]
  node [
    id 1
    label "s4"
    bipartite "species"
  ]
  node [
    id 2
    label "s5"
    bipartite "species"
  ]
  node [
    id 3
    label "r1"
    bipartite "reactions"
  ]
  edge [
    source 0
    target 3
    stoich_coeff 1
  ]
  edge [
    source 1
    target 3
    stoich_coeff -2
  ]
  edge [
    source 2
    target 3
    stoich_coeff 1
  ]
]

graph [
  network_code "6__282_799_1110"
  node [
    id 0
    label "s1"
    bipartite "species"
  ]
  node [
    id 1
    label "s2"
    bipartite "species"
  ]
  node [
    id 2
    label "s3"
    bipartite "species"
  ]
  node [
    id 3
    label "s4"
    bipartite "species"
  ]
  node [
    id 4
    label "s5"
    bipartite "species"
  ]
  node [
    id 5
    label "s6"
    bipartite "species"
  ]
  node [
    id 6
    label "r1"
    bipartite "reactions"
  ]
  node [
    id 7
    label "r2"
    bipartite "reactions"
  ]
  node [
    id 8
    label "r3"
    bipartite "reactions"
  ]
  edge [
    source 0
    target 7
    stoich_coeff 1
  ]
  edge [
    source 0
    target 8
    stoich_coeff 2
  ]
  edge [
    source 1
    target 6
    stoich_coeff 1
  ]
  edge [
    source 1
    target 8
    stoich_coeff 1
  ]
  edge [
    source 2
    target 6
    stoich_coeff 1
  ]
  edge [
    source 2
    target 7
    stoich_coeff 2
  ]
  edge [
    source 2
    target 8
    stoich_coeff -1
  ]
  edge [
    source 3
    target 6
    stoich_coeff -2
  ]
  edge [
    source 3
    target 7
    stoich_coeff -1
  ]
  edge [
    source 3
    target 8
    stoich_coeff -1
  ]
  edge [
    source 4
    target 7
    stoich_coeff -1
  ]
  edge [
    source 4
    target 8
    stoich_coeff -1
  ]
  edge [
    source 5
    target 6
    stoich_coeff 1
  ]
  edge [
    source 5
    target 7
    stoich_coeff -1
  ]
]

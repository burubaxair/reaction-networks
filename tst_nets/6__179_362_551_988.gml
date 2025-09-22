graph [
  network_code "6__179_362_551_988"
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
    label "s5"
    bipartite "species"
  ]
  node [
    id 4
    label "s6"
    bipartite "species"
  ]
  node [
    id 5
    label "r1"
    bipartite "reactions"
  ]
  node [
    id 6
    label "r2"
    bipartite "reactions"
  ]
  node [
    id 7
    label "r3"
    bipartite "reactions"
  ]
  node [
    id 8
    label "r4"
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
    target 5
    stoich_coeff 1
  ]
  edge [
    source 1
    target 6
    stoich_coeff 2
  ]
  edge [
    source 1
    target 7
    stoich_coeff -1
  ]
  edge [
    source 1
    target 8
    stoich_coeff -1
  ]
  edge [
    source 2
    target 5
    stoich_coeff -1
  ]
  edge [
    source 2
    target 6
    stoich_coeff -1
  ]
  edge [
    source 3
    target 5
    stoich_coeff -2
  ]
  edge [
    source 3
    target 7
    stoich_coeff 1
  ]
  edge [
    source 4
    target 5
    stoich_coeff 2
  ]
  edge [
    source 4
    target 6
    stoich_coeff 1
  ]
  edge [
    source 4
    target 7
    stoich_coeff 1
  ]
  edge [
    source 4
    target 8
    stoich_coeff -2
  ]
]

module Magma
using CUDA
using LinearAlgebra: triu, tril
import LinearAlgebra: BlasInt

include("linearsolvers.jl")
using .LibMagma

include("utils.jl")
include("queue.jl")
include("dense/magmaSolvers.jl")
include("dense/factorizations.jl")

export queue

end

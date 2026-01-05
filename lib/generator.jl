# MAGMA.jl binding generator
#
# Usage: julia --project=. generator.jl
#
# This script generates Julia bindings for MAGMA using Clang.jl, then applies custom 
# rewrites specified in the TOML file.

using Clang
using Clang.Generators
using MAGMA_jll

cd(@__DIR__)

const HEADER_BASE = joinpath(MAGMA_jll.artifact_dir, "include")
const MAGMA = joinpath(HEADER_BASE, "magma.h")

headers = [MAGMA]

options = load_options(joinpath(@__DIR__, "generator.toml"))
args = get_default_args()
push!(args, "-I$HEADER_BASE")
push!(args, "-fparse-all-comments")

ctx = create_context(headers, args, options)

# Build without printing first (so we can modify the AST)
build!(ctx, BUILDSTAGE_NO_PRINTING)

"""
Apply custom rewrites to the generated AST based on TOML configuration.
Follows the pattern from CUDA.jl's wrap.jl.
"""
function rewriter!(ctx, options)
    # Get rewrite configurations
    typealias_rewrites = get(get(options, "rewrites", Dict()), "typealias", Dict())
    primitive_rewrites = get(get(options, "rewrites", Dict()), "primitive", Dict())

    for node in get_nodes(ctx.dag)
        isempty(node.exprs) && continue
        expr = node.exprs[1]

        # Handle const expressions (type aliases and primitives)
        inner_expr = expr
        if Meta.isexpr(expr, :const)
            inner_expr = expr.args[1]
        end

        if Meta.isexpr(inner_expr, :(=)) && length(inner_expr.args) == 2
            lhs = inner_expr.args[1]
            if lhs isa Symbol
                name = String(lhs)

                # Rewrite type aliases (e.g., magmaFloat_ptr = Ptr{Cfloat} -> PtrOrCuPtr{Cfloat})
                if haskey(typealias_rewrites, name)
                    new_type = typealias_rewrites[name]
                    inner_expr.args[2] = Meta.parse(new_type)
                    @info "Rewriting typealias $name to $new_type"
                end

                # Rewrite primitives (e.g., magma_int_t = Cint -> Int64)
                if haskey(primitive_rewrites, name)
                    new_type = primitive_rewrites[name]
                    inner_expr.args[2] = Meta.parse(new_type)
                    @info "Rewriting primitive $name to $new_type"
                end
            end
        end

        # Handle function definitions
        if Generators.is_function(node) && !Generators.is_variadic_function(node)
            # Navigate to ccall expression
            # Structure: function name(...) @ccall lib.fn(args...)::rettype end
            if length(expr.args) >= 2 && expr.args[2] isa Expr
                body = expr.args[2]
                if length(body.args) >= 1 && body.args[1] isa Expr
                    ccall_expr = body.args[1]

                    # For @ccall macro: ccall_expr.args[3] contains the call
                    if ccall_expr.head == :macrocall && length(ccall_expr.args) >= 3
                        call = ccall_expr.args[3]
                        if call isa Expr && call.head == :(::) && length(call.args) >= 1
                            fn_call = call.args[1]
                            if fn_call isa Expr && fn_call.head == :call
                                # Get function name from lib.fn expression
                                target_expr = fn_call.args[1]
                                if target_expr isa Expr && target_expr.head == :. && length(target_expr.args) >= 2
                                    fn = String(target_expr.args[2].value)

                                    # Look up API options for this function
                                    if haskey(options, "api") && haskey(options["api"], fn)
                                        fn_options = options["api"][fn]
                                        argtypes = get(fn_options, "argtypes", Dict())

                                        # Apply type rewrites
                                        arg_exprs = fn_call.args[2:end]
                                        for (arg, typ) in argtypes
                                            i = parse(Int, arg)
                                            if i in 1:length(arg_exprs)
                                                arg_expr = arg_exprs[i]
                                                if arg_expr isa Expr && arg_expr.head == :(::) && length(arg_expr.args) >= 2
                                                    arg_expr.args[2] = Meta.parse(typ)
                                                    @info "Rewriting $fn argument $i to $typ"
                                                end
                                            else
                                                @warn "Invalid argtypes for $fn: index $arg is out of bounds"
                                            end
                                        end
                                    end
                                end
                            end
                        end
                    end
                end
            end
        end
    end
end

# Apply rewrites
rewriter!(ctx, options)

# Now print the modified AST
build!(ctx, BUILDSTAGE_PRINTING_ONLY)

@info "Generation complete. Output written to $(options["general"]["output_file_path"])"

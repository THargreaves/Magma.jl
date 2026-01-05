# MAGMA.jl binding generator
#
# Usage: julia --project=. generator.jl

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

build!(ctx, BUILDSTAGE_NO_PRINTING)

function rewriter!(ctx, options)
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

                if haskey(typealias_rewrites, name)
                    new_type = typealias_rewrites[name]
                    inner_expr.args[2] = Meta.parse(new_type)
                    @info "Rewriting typealias $name to $new_type"
                end

                if haskey(primitive_rewrites, name)
                    new_type = primitive_rewrites[name]
                    inner_expr.args[2] = Meta.parse(new_type)
                    @info "Rewriting primitive $name to $new_type"
                end
            end
        end

        # Handle function definitions
        if Generators.is_function(node) && !Generators.is_variadic_function(node)
            call_expr = expr.args[2].args[1].args[3]

            target_expr = call_expr.args[1].args[1]
            fn = String(target_expr.args[2].value)

            # Look up API options for this function
            fn_options = Dict{String,Any}()
            templates = Dict{String,Any}()
            template_types = nothing
            if haskey(options, "api")
                names = [fn]

                # Template rewrite: magma_[scdz]gemm_batched -> magma_𝕏gemm_batched
                # Uses T for the main type and S for the scalar type
                for name in copy(names), (typcode, (T, S)) in [
                    "s" => ("Cfloat", "Cfloat"),
                    "d" => ("Cdouble", "Cdouble"),
                    "c" => ("magmaFloatComplex", "Cfloat"),
                    "z" => ("magmaDoubleComplex", "Cdouble")
                ]
                    # Match pattern like magma_sgemm or magmablas_sgemm
                    for prefix in ["magma_", "magmablas_"]
                        if startswith(name, prefix * typcode)
                            template_name = prefix * "𝕏" * name[length(prefix)+2:end]
                            if haskey(options["api"], template_name)
                                templates[template_name] = ["T" => T, "S" => S]
                                push!(names, template_name)
                            end
                        end
                    end
                end

                for name in names
                    template_types = get(templates, name, nothing)
                    if haskey(options["api"], name)
                        fn_options = options["api"][name]
                        break
                    end
                end
            end

            # Rewrite argument types
            arg_exprs = call_expr.args[1].args[2:end]
            argtypes = get(fn_options, "argtypes", Dict())
            for (arg, typ) in argtypes
                i = parse(Int, arg)
                i in 1:length(arg_exprs) || error("invalid argtypes for $fn: index $arg is out of bounds")

                if template_types !== nothing
                    typ = replace(typ, template_types...)
                end

                arg_exprs[i].args[2] = Meta.parse(typ)
                @info "Rewriting $fn argument $i to $typ"
            end
        end
    end
end

rewriter!(ctx, options)

build!(ctx, BUILDSTAGE_PRINTING_ONLY)

@info "Generation complete. Output written to $(options["general"]["output_file_path"])"

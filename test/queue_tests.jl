using Magma
using Magma.LibMagma
using CUDA
using Test

"""
Run a batched GEMM using MAGMA with the given queue.
dA, dB, dC should be created via CUDA.CUBLAS.unsafe_strided_batch.
"""
function run_batched_gemm!(dC, dA, dB, D, N, queue)
    LibMagma.magma_sgemm_batched(
        Magma.MagmaNoTrans,
        Magma.MagmaNoTrans,
        D,              # m
        D,              # n
        D,              # k
        1.0f0,          # alpha
        dA,             # dA_array
        D,              # ldda
        dB,             # dB_array
        D,              # lddb
        0.0f0,          # beta
        dC,             # dC_array
        D,              # lddc
        N,              # batchCount
        queue,
    )
end

@testset "Queue synchronization" begin
    D = 32
    N = 2^16  # Large batch to ensure async behavior

    A = CUDA.rand(Float32, D, D, N)
    B = CUDA.rand(Float32, D, D, N)
    C = CUDA.zeros(Float32, D, D, N)
    CUDA.synchronize()

    # Create batched pointer arrays
    dA = CUDA.CUBLAS.unsafe_strided_batch(A)
    dB = CUDA.CUBLAS.unsafe_strided_batch(B)
    dC = CUDA.CUBLAS.unsafe_strided_batch(C)

    # Warmup: compile the function
    q_warmup = Magma.queue()
    run_batched_gemm!(dC, dA, dB, D, N, q_warmup)
    CUDA.synchronize()
    C .= 0
    CUDA.synchronize()

    @testset "Magma.queue() syncs with CUDA.synchronize()" begin
        q = Magma.queue()
        run_batched_gemm!(dC, dA, dB, D, N, q)
        CUDA.synchronize()

        # Result should be complete since queue uses same CUDA stream
        result = Array(C[:, :, N])
        @test all(result .!= 0.0f0)
    end

    C .= 0
    CUDA.synchronize()

    @testset "Independent MAGMA queue does NOT sync with CUDA.synchronize()" begin
        # Create a queue from scratch (independent stream)
        independent_queue = Ref{LibMagma.magma_queue_t}()
        LibMagma.magma_queue_create_internal(0, independent_queue, C_NULL, C_NULL, 0)

        run_batched_gemm!(dC, dA, dB, D, N, independent_queue[])
        CUDA.synchronize()  # This only syncs the CUDA stream, not MAGMA's independent queue

        # Result should be incomplete since streams are different
        # The last batch (N) is unlikely to be complete yet
        result_before_sync = Array(C[:, :, N])
        @test any(result_before_sync .== 0.0f0)

        # Now sync with MAGMA explicitly
        LibMagma.magma_queue_sync_internal(independent_queue[], C_NULL, C_NULL, 0)
        result_after_sync = Array(C[:, :, N])

        # After explicit MAGMA sync, result should definitely be complete
        @test all(result_after_sync .!= 0.0f0)

        # Clean up
        LibMagma.magma_queue_destroy_internal(independent_queue[], C_NULL, C_NULL, 0)
    end

    # Free batched pointer arrays
    CUDA.unsafe_free!(dA)
    CUDA.unsafe_free!(dB)
    CUDA.unsafe_free!(dC)
end

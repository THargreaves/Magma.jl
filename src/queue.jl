# Automatic MAGMA queue management
# Queues are created from CUDA's existing stream/handles and cached per-task

const magma_initialized = Ref{Bool}(false)
const magma_init_lock = ReentrantLock()

"""
    ensure_initialized()

Lazily initialize MAGMA on first use. Registers atexit hook for cleanup.
"""
function ensure_initialized()
    magma_initialized[] && return
    @lock magma_init_lock begin
        magma_initialized[] && return
        LibMagma.magma_init()
        magma_initialized[] = true
        atexit() do
            LibMagma.magma_finalize()
        end
    end
end

"""
    queue_create_from_cuda(device, stream, cublas_handle, cusparse_handle)

Create a MAGMA queue wrapping existing CUDA resources.
Note: Uses direct ccall because auto-generated binding has incorrect types.
"""
function queue_create_from_cuda(
    device::LibMagma.magma_device_t,
    stream::CUDA.CuStream,
    cublas_handle::CUDA.CUBLAS.cublasHandle_t,
    cusparse_handle::CUDA.CUSPARSE.cusparseHandle_t,
)
    queue_ref = Ref{LibMagma.magma_queue_t}()
    ccall(
        (:magma_queue_create_from_cuda_internal, LibMagma.libmagma),
        Cvoid,
        (
            LibMagma.magma_device_t,
            CUDA.CUstream,
            CUDA.CUBLAS.cublasHandle_t,
            CUDA.CUSPARSE.cusparseHandle_t,
            Ptr{LibMagma.magma_queue_t},
            Ptr{Cchar},
            Ptr{Cchar},
            Cint,
        ),
        device,
        stream,
        cublas_handle,
        cusparse_handle,
        queue_ref,
        C_NULL,
        C_NULL,
        0,
    )
    return queue_ref[]
end

function queue_destroy(queue::LibMagma.magma_queue_t)
    LibMagma.magma_queue_destroy_internal(queue, C_NULL, C_NULL, 0)
end

"""
    queue()

Get a MAGMA queue for the current CUDA context and stream.

The queue is cached per-task and automatically matches CUDA.jl's active state,
so `CUDA.synchronize()` will sync MAGMA operations.

# Example
```julia
using Magma, CUDA

A = CUDA.rand(100, 100)
q = Magma.queue()
# Use q with MAGMA functions...
CUDA.synchronize()  # This syncs MAGMA operations too
```
"""
function queue()
    ensure_initialized()
    cuda = CUDA.active_state()

    # Per-task dict of queues, keyed by (context, stream)
    queues = get!(
        task_local_storage(),
        :MAGMA_queues,
    ) do
        Dict{
            Tuple{CUDA.CuContext,CUDA.CuStream},
            LibMagma.magma_queue_t,
        }()
    end::Dict{Tuple{CUDA.CuContext,CUDA.CuStream},LibMagma.magma_queue_t}

    key = (cuda.context, cuda.stream)

    get!(queues, key) do
        # Get current MAGMA device
        device_ref = Ref{LibMagma.magma_device_t}()
        LibMagma.magma_getdevice(device_ref)

        # Create queue from current CUDA state
        new_queue = queue_create_from_cuda(
            device_ref[],
            cuda.stream,
            CUDA.CUBLAS.handle(),
            CUDA.CUSPARSE.handle(),
        )

        # Cleanup when task is finalized
        finalizer(current_task()) do _
            queue_destroy(new_queue)
        end

        new_queue
    end
end

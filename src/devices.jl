device(v::T) where T <: AbstractArray = cpu
device(v::SubArray{T,N,P,I,L}) where {T, N, P <: AbstractArray, I, L} = cpu
function device(c)
    p = Flux.params(c)
    length(p) > 0 ? device(p[1]) : cpu
end

# Call F with input x but ensure they are both on the device of F
gpucall(F, x::AbstractArray) = cpu(F(gpu(x)))

cpucall(F, x::AbstractArray) = F(x)

mdcall(F, x, device) = device == gpu ? gpucall(F,x) : cpucall(F, x)

@inline function bslice(v, i)
    nd = ndims(v)
    if nd == 2
        return view(v,:,i)
    elseif nd == 3
        return view(v, :, :, i)
    elseif nd == 4
        return view(v, :, :, :, i)
    else
        return view(v, ntuple(x->:, nd-1)..., i)
    end
end

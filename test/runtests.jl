using Test, Crux

## Only run CUDA tests if requested
USE_CUDA = get(ENV, "CRUX_TEST_CUDA", "false") == "true"
if USE_CUDA
	using Pkg
	Pkg.add(name = "CUDA", version = "5.11")
	using CUDA
	CUDA.allowscalar(false)
end

## Run functionality tests
@testset "README example" begin
	include("readme.jl")
end
@testset "spaces" begin
	include("spaces_tests.jl")
end
USE_CUDA && @testset "devices" begin
	include("devices_tests.jl")
end
@testset "util" begin
	include("util_tests.jl")
end
@testset "buffer" begin
	include("experience_buffer_tests.jl")
end
@testset "policy" begin
	include("policy_tests.jl")
end
@testset "logging" begin
	include("logging_tests.jl")
end
@testset "extras" begin
	include("extras_tests.jl")
end
@testset "solver" begin
	include("gym/solver_tests.jl")
end
@testset "sampler" begin
	include("gym/sampler_tests.jl")
end
@testset "analysis" begin
	include("analysis.jl")
end

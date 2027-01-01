--
-- tobytes int64/float16/complex, SeedSequence, bit generators, generator sync.
--

local numlua = require("numlua")
local torch = require("torch")

test("tobytes encodes int64 and float16 with frombuffer round-trip",
  function()
    local integers = numlua.array({ 1, -2, -1 }, { dtype = "int64" })
    local bytes = numlua.tobytes(integers)
    assert_eq(#bytes, 24)
    local restored = numlua.frombuffer(bytes, "int64")
    assert_dtype(restored, "int64")
    assert_tensor(restored, { 1, -2, -1 })
    assert_eq(numlua.tobytes(
      numlua.array({ -1 }, { dtype = "int64" })),
      string.rep("\255", 8))
    local halves = numlua.array({ 1, -2, 0.5 }, { dtype = "float16" })
    local half_bytes = numlua.tobytes(halves)
    assert_eq(#half_bytes, 6)
    local half_restored = numlua.frombuffer(half_bytes, "float16")
    assert_dtype(half_restored, "float16")
    assert_near(half_restored:totable(), { 1, -2, 0.5 }, 1e-3)
  end)

test("tobytes encodes complex64 and complex128 with frombuffer round-trip",
  function()
    local c64 = torch.complex(
      torch.tensor({ 1, -2 }, { dtype = "float32" }),
      torch.tensor({ 3, 4 }, { dtype = "float32" }))
    local bytes64 = numlua.tobytes(c64)
    assert_eq(#bytes64, 16)
    local restored64 = numlua.frombuffer(bytes64, "complex64")
    assert_dtype(restored64, "complex64")
    assert_near(restored64:real():totable(), { 1, -2 }, 1e-6)
    assert_near(restored64:imag():totable(), { 3, 4 }, 1e-6)
    local c128 = torch.complex(
      torch.tensor({ 1.25 }, { dtype = "float64" }),
      torch.tensor({ -2.5 }, { dtype = "float64" }))
    local bytes128 = numlua.tobytes(c128)
    assert_eq(#bytes128, 16)
    local restored128 = numlua.frombuffer(bytes128, "complex128")
    assert_dtype(restored128, "complex128")
    assert_near(restored128:real():get(1), 1.25, 0)
    assert_near(restored128:imag():get(1), -2.5, 0)
  end)

test("SeedSequence generates reproducible states and spawns children",
  function()
    local first = numlua.random.SeedSequence(12345)
    local second = numlua.random.SeedSequence(12345)
    assert_eq(#first.spawn_key, 0)
    assert_eq(first.pool_size, 4)
    local state_a = first:generate_state(4)
    local state_b = second:generate_state(4)
    assert_shape(state_a, { 4 })
    assert_dtype(state_a, "int64")
    assert_near(state_a:totable(), state_b:totable(), 0)
    local other = numlua.random.SeedSequence(54321):generate_state(4)
    assert_true(state_a:ne(other):any():item() ~= false)
    local children = first:spawn(2)
    assert_eq(#children, 2)
    assert_eq(first.n_children_spawned, 2)
    assert_near(children[1].spawn_key, { 0 })
    assert_near(children[2].spawn_key, { 1 })
    local child_state = children[1]:generate_state(3)
    assert_shape(child_state, { 3 })
    assert_true(child_state:ne(first:generate_state(3)):any():item() ~= false)
    assert_error(function() first:generate_state(-1) end, "non-negative")
    assert_error(function() first:spawn(1.5) end, "non-negative")
    assert_error(function()
      numlua.random.SeedSequence(1, {}, 0)
    end, "pool_size")
  end)

test("bit generator classes expose state and random_raw helpers", function()
  for _, name in ipairs({ "PCG64", "MT19937", "SFC64", "Philox" }) do
    local generator = numlua.random[name](42)
    local state = generator:get_state()
    assert_eq(state.algorithm, name)
    assert_eq(type(state.state), "number")
    local first = generator:random_raw(4)
    assert_shape(first, { 4 })
    assert_dtype(first, "int64")
    local restored = numlua.random[name](42)
    assert_near(restored:random_raw(4):totable(), first:totable(), 0)
    local scalar = generator:random_raw()
    assert_eq(type(scalar), "number")
    local saved = restored:get_state()
    restored:seed(100)
    assert_true(restored:get_state().state ~= saved.state)
    restored:set_state(saved)
    assert_eq(restored._state, saved.state)
    assert_error(function() restored:random_raw(-1) end, "non-negative")
    assert_error(function() restored:seed(1.5) end, "integer")
  end
  assert_eq(tostring(numlua.random.PCG64), "PCG64")
end)

test("Generator.bit_generator stays synchronized with generator state",
  function()
    local generator = numlua.random.default_rng(7)
    local bit_generator = generator.bit_generator
    assert_true(bit_generator ~= nil)
    assert_eq(bit_generator.algorithm, "PCG64")
    assert_eq(bit_generator._state, generator:get_state().state)
    generator:random(3)
    assert_eq(bit_generator._state, generator:get_state().state)
    local saved = generator:get_state()
    generator:set_state(saved)
    assert_eq(bit_generator._state, saved.state)
    local derived = numlua.random.default_rng(bit_generator)
    assert_true(derived.bit_generator == bit_generator)
    derived:random(2)
    assert_eq(bit_generator._state, derived:get_state().state)
    assert_error(function() numlua.random.default_rng("bad") end,
      "expects")
  end)

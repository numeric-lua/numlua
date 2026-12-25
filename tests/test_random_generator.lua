--
-- random.default_rng and Generator object methods.
--

local numlua = require("numlua")

test("default_rng creates independent reproducible streams", function()
  numlua.random.seed(999)
  local global_state = numlua.random.get_state()
  local first = numlua.random.default_rng(42)
  local second = numlua.random.default_rng(42)
  local a = first:random({ 4 }):totable()
  local b = second:random_sample({ 4 }):totable()
  assert_near(a, b, 0)
  assert_near(numlua.random.get_state(), global_state, 0)
  assert_true(numlua.random.default_rng(first) == first)
  assert_error(function()
    numlua.random.default_rng(1.5)
  end, "integer seed")
end)

test("Generator random/uniform/integers/bytes methods", function()
  local rng = numlua.random.default_rng(7)
  local unit = rng:random({ 5 })
  assert_shape(unit, { 5 })
  for _, value in ipairs(unit:totable()) do
    assert_true(value >= 0 and value < 1)
  end
  local uniform = rng:uniform(-1, 1, { 3 })
  assert_shape(uniform, { 3 })
  for _, value in ipairs(uniform:totable()) do
    assert_true(value >= -1 and value < 1)
  end
  local ints = rng:integers(0, 3, { 4 })
  assert_eq(ints:dtype(), "int64")
  for _, value in ipairs(ints:totable()) do
    assert_true(value >= 0 and value < 3)
  end
  local endpoint = rng:integers(2, 4, { 10 }, true)
  for _, value in ipairs(endpoint:totable()) do
    assert_true(value >= 2 and value <= 4)
  end
  local int32 = rng:integers(5)
  assert_eq(int32:dtype(), "int64")
  assert_true(int32:item() >= 0 and int32:item() < 5)
  local casted = rng:integers(0, 2, { 2 }, false, "int32")
  assert_eq(casted:dtype(), "int32")
  assert_eq(#rng:bytes(6), 6)
  assert_eq(select("#", rng:random()), 1)
  assert_shape(rng:random(), {})
end)

test("Generator distribution methods", function()
  local rng = numlua.random.default_rng(11)
  local n = rng:normal(2, 0.5, { 4 })
  assert_shape(n, { 4 })
  assert_shape(rng:standard_normal({ 3 }), { 3 })
  local exp = rng:exponential(2, { 4 })
  for _, value in ipairs(exp:totable()) do assert_true(value >= 0) end
  assert_shape(rng:poisson(3, { 4 }), { 4 })
  local bin = rng:binomial(4, 0.5, { 5 })
  for _, value in ipairs(bin:totable()) do
    assert_true(value >= 0 and value <= 4)
  end
  assert_shape(rng:gamma(2, 1, { 3 }), { 3 })
  assert_shape(rng:beta(2, 2, { 3 }), { 3 })
  local geo = rng:geometric(1, { 3 })
  assert_tensor(geo, { 1, 1, 1 })
end)

test("Generator choice/shuffle/permutation methods", function()
  local rng = numlua.random.default_rng(13)
  local chosen = rng:choice({ 10, 20, 30 }, { 5 })
  assert_shape(chosen, { 5 })
  for _, value in ipairs(chosen:totable()) do
    assert_true(value == 10 or value == 20 or value == 30)
  end
  local sample = rng:choice({ 1, 2, 3, 4 }, 4, false):totable()
  table.sort(sample)
  assert_near(sample, { 1, 2, 3, 4 }, 0)
  local t = numlua.array({ 1, 2, 3, 4 }, { dtype = "int64" })
  assert_true(rng:shuffle(t) == t)
  local sorted = t:totable(); table.sort(sorted)
  assert_near(sorted, { 1, 2, 3, 4 }, 0)
  local perm = rng:permutation(5):totable()
  table.sort(perm)
  assert_near(perm, { 1, 2, 3, 4, 5 }, 0)
  assert_error(function() rng:shuffle(t, 2) end, "out of range")
end)

test("Generator state and seed methods replay streams", function()
  local rng = numlua.random.default_rng(21)
  local state = rng:get_state()
  assert_eq(state.algorithm, "xorshift32")
  local first = rng:random({ 4 }):totable()
  rng:set_state(state)
  assert_near(rng:random({ 4 }):totable(), first, 0)
  rng:seed(21)
  local replay = numlua.random.default_rng(21)
  assert_near(rng:random({ 3 }):totable(), replay:random({ 3 }):totable(), 0)
  assert_error(function() rng:set_state({ state = 0 }) end, "4294967295")
  assert_error(function() rng:seed(1.5) end, "integer")
  assert_error(function() rng:set_state(1) end, "state table")
end)

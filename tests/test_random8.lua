--
-- triangular, hypergeometric, zipf, wald, vonmises.
--

local numlua = require("numlua")

test("triangular stays within its support", function()
  numlua.random.seed(81)
  local values = numlua.random.triangular(-1, 0, 2, { 30 }):totable()
  for index = 1, #values do
    assert_true(values[index] >= -1 and values[index] <= 2)
  end
  assert_error(function() numlua.random.triangular(1, 0, 2) end,
    "left <= mode")
end)

test("hypergeometric counts bounded successes", function()
  numlua.random.seed(82)
  local values = numlua.random.hypergeometric(5, 5, 4, { 20 })
  assert_eq(values:dtype(), "int64")
  for _, value in ipairs(values:totable()) do
    assert_true(value >= 0 and value <= 4 and value % 1 == 0)
  end
  assert_error(function() numlua.random.hypergeometric(2, 2, 5) end,
    "exceed")
end)

test("zipf returns integers at least one", function()
  numlua.random.seed(83)
  local values = numlua.random.zipf(2, { 20 })
  assert_eq(values:dtype(), "int64")
  for _, value in ipairs(values:totable()) do assert_true(value >= 1) end
  assert_error(function() numlua.random.zipf(1) end, "greater than one")
end)

test("wald returns positive values", function()
  numlua.random.seed(84)
  local values = numlua.random.wald(1, 2, { 20 }):totable()
  for index = 1, #values do assert_true(values[index] > 0) end
  assert_error(function() numlua.random.wald(0, 1) end, "positive")
end)

test("vonmises stays within pi of mu", function()
  numlua.random.seed(85)
  local values = numlua.random.vonmises(0, 2, { 20 }):totable()
  for index = 1, #values do
    assert_true(math.abs(values[index]) <= math.pi + 1e-12)
  end
  assert_error(function() numlua.random.vonmises(0, -1) end, "non-negative")
end)

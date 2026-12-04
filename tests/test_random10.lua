--
-- random aliases, bytes, and multivariate hypergeometric.
--

local numlua = require("numlua")

test("random aliases mirror random_sample", function()
  numlua.random.seed(101)
  local a = numlua.random.random({ 4 }):totable()
  numlua.random.seed(101)
  local b = numlua.random.ranf({ 4 }):totable()
  numlua.random.seed(101)
  local c = numlua.random.sample({ 4 }):totable()
  for index = 1, 4 do
    assert_eq(a[index], b[index])
    assert_eq(a[index], c[index])
  end
end)

test("random.bytes returns the requested length", function()
  numlua.random.seed(102)
  local value = numlua.random.bytes(8)
  assert_eq(#value, 8)
  assert_error(function() numlua.random.bytes(-1) end, "non-negative")
end)

test("multivariate_hypergeometric counts sum to samples", function()
  numlua.random.seed(103)
  local values = numlua.random.multivariate_hypergeometric(
    { 5, 3, 2 }, 4, { 10 })
  assert_shape(values, { 10, 3 })
  assert_eq(values:dtype(), "int64")
  for row = 1, 10 do
    local total = values:get(row, 1) + values:get(row, 2) +
      values:get(row, 3)
    assert_eq(total, 4)
  end
end)

test("multivariate_hypergeometric supports scalar shape", function()
  numlua.random.seed(104)
  local value = numlua.random.multivariate_hypergeometric({ 2, 2 }, 2)
  assert_shape(value, { 2 })
  assert_eq(value:sum():item(), 2)
end)

test("multivariate_hypergeometric validates counts", function()
  assert_error(function()
    numlua.random.multivariate_hypergeometric({ 1, 2 }, 4)
  end, "exceed")
  assert_error(function()
    numlua.random.multivariate_hypergeometric({ -1, 2 }, 1)
  end, "non-negative")
end)

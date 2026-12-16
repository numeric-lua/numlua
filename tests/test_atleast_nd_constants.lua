--
-- atleast_nd and NumPy numeric constants.
--

local numlua = require("numlua")

test("atleast_nd promotes array-like inputs", function()
  assert_shape(numlua.atleast_nd(5, 3), { 1, 1, 1 })
  assert_shape(numlua.atleast_nd({ 1, 2 }, 3), { 1, 1, 2 })
end)

test("atleast_nd preserves rank and optional copy", function()
  local source = numlua.array({ { 1, 2 } })
  assert_true(numlua.atleast_nd(source, 1) == source)
  local copied = numlua.atleast_nd(source, 1, true)
  assert_true(copied ~= source)
  assert_tensor(copied, { { 1, 2 } })
end)

test("pi and e constants match Lua math", function()
  assert_near(numlua.pi, math.pi, 0)
  assert_near(numlua.e, math.exp(1), 0)
end)

test("inf and nan constants are IEEE values", function()
  assert_eq(numlua.inf, math.huge)
  assert_true(numlua.nan ~= numlua.nan)
end)

test("atleast_nd validates arguments", function()
  assert_error(function() numlua.atleast_nd({ 1 }, -1) end, "non-negative")
  assert_error(function() numlua.atleast_nd({ 1 }, 2, 1) end, "copy")
end)

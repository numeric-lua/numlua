--
-- poly1d reverse scalar arithmetic, assignment, and polyval composition.
--

local numlua = require("numlua")

test("poly1d supports scalar-left addition and multiplication", function()
  local p = numlua.poly1d({ 1, 2, 3 })
  assert_tensor((2 + p).c, { 1, 2, 5 })
  assert_tensor((2 * p).c, { 2, 4, 6 })
  assert_true((2 + p) == (p + 2))
  assert_true((2 * p) == (p * 2))
end)

test("poly1d supports scalar-left subtraction", function()
  local p = numlua.poly1d({ 1, 2, 3 })
  assert_tensor((2 - p).c, { -1, -2, -1 })
  assert_tensor((p - 2).c, { 1, 2, 1 })
end)

test("poly1d supports scalar-left coefficientwise division", function()
  local p = numlua.poly1d({ 1, 2, 3 })
  assert_near((2 / p).c:totable(), { 2, 1, 2 / 3 }, 1e-9)
  assert_error(function()
    return 2 / numlua.poly1d({ 1, 0, 2 })
  end, "division by zero")
end)

test("poly1d coefficient assignment updates and extends", function()
  local p = numlua.poly1d({ 1, 2, 3 })
  p[0] = 7
  assert_tensor(p.c, { 1, 2, 7 })
  p[1] = 4
  assert_tensor(p.c, { 1, 4, 7 })
  p[3] = 9
  assert_tensor(p.c, { 9, 1, 4, 7 })
  assert_eq(p.order, 3)
  assert_eq(p[3], 9)
  assert_error(function() p[-1] = 2 end, "negative powers")
  assert_error(function() p[0] = "x" end, "number")
end)

test("polyval composes poly1d arguments", function()
  local p = numlua.poly1d({ 1, 2, 3 })
  local q = numlua.poly1d({ 1, 1 })
  local composed = numlua.polyval(p, q)
  assert_true(composed == numlua.poly1d({ 1, 4, 6 }))
  assert_true(numlua.polyval({ 1, 2, 3 }, q) == composed)
end)

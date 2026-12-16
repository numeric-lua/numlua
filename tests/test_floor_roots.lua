--
-- floor_divide/float_power, clip table bounds, and real roots.
--

local numlua = require("numlua")

test("floor_divide accepts tables", function()
  assert_tensor(numlua.floor_divide({ 5, -5 }, { 2, 2 }), { 2, -3 })
end)

test("float_power accepts tables", function()
  local result = numlua.float_power({ 2, 3 }, { 2, 2 })
  assert_dtype(result, "float64")
  assert_tensor(result, { 4, 9 })
end)

test("clip accepts table bounds", function()
  assert_tensor(numlua.clip({ 1, 5 }, { 2, 0 }, { 3, 4 }), { 2, 4 })
end)

test("roots finds real quadratic roots", function()
  local roots = numlua.roots({ 1, -3, 2 }):totable()
  table.sort(roots)
  assert_near(roots, { 1, 2 }, 1e-5)
end)

test("roots finds real cubic roots and rejects complex", function()
  local roots = numlua.roots({ 1, -6, 11, -6 }):totable()
  table.sort(roots)
  assert_near(roots, { 1, 2, 3 }, 1e-4)
  assert_error(function() numlua.roots({ 1, 0, 1 }) end, "complex roots")
end)

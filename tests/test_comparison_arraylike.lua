--
-- Array-like inputs for comparison helpers.
--

local numlua = require("numlua")

test("isclose accepts tables", function()
  assert_tensor(numlua.isclose({ 1, 2 }, { 1, 2 }), { true, true })
end)

test("allclose accepts tables", function()
  assert_eq(numlua.allclose({ 1, 2 }, { 1, 2 }), true)
end)

test("array_equal accepts tables", function()
  assert_eq(numlua.array_equal({ 1, 2 }, { 1, 2 }), true)
  assert_eq(numlua.array_equal({ 1, 2 }, { 1, 3 }), false)
end)

test("array_equiv accepts tables", function()
  assert_eq(numlua.array_equiv({ { 1, 2 } }, { 1, 2 }), true)
end)

test("isin accepts a table element", function()
  assert_tensor(numlua.isin({ 1, 2, 3 }, { 2, 4 }), { false, true, false })
end)

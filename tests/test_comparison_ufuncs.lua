--
-- Elementwise comparison ufuncs.
--

local numlua = require("numlua")

test("equal and not_equal accept tables", function()
  assert_tensor(numlua.equal({ 1, 2 }, { 1, 3 }), { true, false })
  assert_tensor(numlua.not_equal({ 1, 2 }, { 1, 3 }), { false, true })
end)

test("greater accepts tables and scalars", function()
  assert_tensor(numlua.greater({ 1, 3 }, 2), { false, true })
end)

test("greater_equal accepts tables", function()
  assert_tensor(numlua.greater_equal({ 1, 2, 3 }, { 1, 3, 2 }),
    { true, false, true })
end)

test("less accepts tables", function()
  assert_tensor(numlua.less({ 1, 3 }, { 2, 2 }), { true, false })
end)

test("less_equal accepts tables", function()
  assert_tensor(numlua.less_equal({ 1, 2, 3 }, { 1, 3, 2 }),
    { true, true, false })
end)

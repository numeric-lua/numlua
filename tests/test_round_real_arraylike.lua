--
-- around/rint/isreal/iscomplex/angle helpers.
--

local numlua = require("numlua")

test("around accepts a table and decimals", function()
  assert_tensor(numlua.around({ 1.234, 5.678 }, 2), { 1.23, 5.68 })
  assert_tensor(numlua.around({ 123, 456 }, -2), { 100, 500 })
end)

test("rint accepts a table", function()
  assert_tensor(numlua.rint({ 1.6, -1.6 }), { 2, -2 })
end)

test("isreal accepts tables and scalars", function()
  assert_tensor(numlua.isreal({ 1, 2 }), { true, true })
  assert_eq(numlua.isreal(1), true)
end)

test("iscomplex accepts tables and scalars", function()
  assert_tensor(numlua.iscomplex({ 1, 2 }), { false, false })
  assert_eq(numlua.iscomplex(1), false)
end)

test("angle accepts a table", function()
  assert_near(numlua.angle({ -1, 0, 2 }):totable(),
    { math.pi, 0, 0 }, 1e-6)
end)

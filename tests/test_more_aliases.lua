--
-- positive/absolute and inverse-hyperbolic aliases.
--

local numlua = require("numlua")

test("positive accepts a table and preserves values", function()
  assert_tensor(numlua.positive({ -1, 2 }), { -1, 2 })
end)

test("absolute accepts a table", function()
  assert_tensor(numlua.absolute({ -1, 2 }), { 1, 2 })
end)

test("arcsinh accepts a table", function()
  assert_near(numlua.arcsinh({ 0 }):get(1), 0, 1e-6)
end)

test("arccosh accepts a table", function()
  assert_near(numlua.arccosh({ 1 }):get(1), 0, 1e-6)
end)

test("arctanh accepts a table", function()
  assert_near(numlua.arctanh({ 0 }):get(1), 0, 1e-6)
end)

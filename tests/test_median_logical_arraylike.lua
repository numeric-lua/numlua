--
-- Array-like inputs for median/quantile/percentile/any/all.
--

local numlua = require("numlua")

test("median accepts a table", function()
  assert_near(numlua.median({ 1, 3, 2 }), 2, 1e-6)
end)

test("quantile accepts a table", function()
  assert_near(numlua.quantile({ 1, 2, 3, 4 }, 0.5), 2.5, 1e-6)
end)

test("percentile accepts a table", function()
  assert_near(numlua.percentile({ 1, 2, 3, 4 }, 50), 2.5, 1e-6)
end)

test("any accepts a table", function()
  assert_eq(numlua.any({ 0, 0, 1 }):item(), true)
end)

test("all accepts a table", function()
  assert_eq(numlua.all({ 1, 1, 0 }):item(), false)
end)

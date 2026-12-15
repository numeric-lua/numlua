--
-- NumPy 2.x cumulative aliases and scalar extraction.
--

local numlua = require("numlua")

test("cumulative_sum accepts a table", function()
  assert_tensor(numlua.cumulative_sum({ 1, 2, 3 }), { 1, 3, 6 })
end)

test("cumulative_prod accepts a table", function()
  assert_tensor(numlua.cumulative_prod({ 2, 3, 4 }), { 2, 6, 24 })
end)

test("rank alias accepts tables", function()
  assert_eq(numlua.rank({ { 1, 2 }, { 3, 4 } }), 2)
end)

test("alen alias accepts tables", function()
  assert_eq(numlua.alen({ { 1, 2 }, { 3, 4 } }), 4)
end)

test("asscalar extracts a single element", function()
  assert_eq(numlua.asscalar({ 7 }), 7)
  assert_eq(numlua.asscalar(3), 3)
  assert_error(function() numlua.asscalar({ 1, 2 }) end, "single-element")
end)

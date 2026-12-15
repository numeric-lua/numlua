--
-- Array-like prototypes for *_like and copyto destination.
--

local numlua = require("numlua")

test("zeros_like accepts a table", function()
  assert_tensor(numlua.zeros_like({ 1, 2 }), { 0, 0 })
end)

test("ones_like accepts a table", function()
  assert_tensor(numlua.ones_like({ { 1, 2 } }), { { 1, 1 } })
end)

test("empty_like accepts a table", function()
  assert_shape(numlua.empty_like({ { 1, 2 }, { 3, 4 } }), { 2, 2 })
end)

test("full_like accepts a table", function()
  assert_tensor(numlua.full_like({ 1, 2 }, 7), { 7, 7 })
end)

test("copyto accepts a table destination", function()
  local result = numlua.copyto({ 1, 2 }, { 3, 4 })
  assert_tensor(result, { 3, 4 })
end)

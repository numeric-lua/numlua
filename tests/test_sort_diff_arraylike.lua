--
-- Array-like inputs for diff/cumsum/cumprod/sort/argsort.
--

local numlua = require("numlua")

test("diff accepts a table", function()
  assert_tensor(numlua.diff({ 1, 4, 9 }), { 3, 5 })
end)

test("cumsum accepts a table", function()
  assert_tensor(numlua.cumsum({ 1, 2, 3 }), { 1, 3, 6 })
end)

test("cumprod accepts a table", function()
  assert_tensor(numlua.cumprod({ 2, 3, 4 }), { 2, 6, 24 })
end)

test("sort accepts a table", function()
  assert_tensor(numlua.sort({ 3, 1, 2 }), { 1, 2, 3 })
end)

test("argsort accepts a table", function()
  assert_tensor(numlua.argsort({ 3, 1, 2 }), { 2, 3, 1 })
end)

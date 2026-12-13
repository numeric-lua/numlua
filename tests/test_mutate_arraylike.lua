--
-- Array-like inputs for append/pad/delete/insert/put.
--

local numlua = require("numlua")

test("append accepts a table input", function()
  assert_tensor(numlua.append({ 1, 2 }, { 3 }), { 1, 2, 3 })
end)

test("pad accepts a table", function()
  assert_tensor(numlua.pad({ 1, 2 }, 1, "constant"), { 0, 1, 2, 0 })
end)

test("delete accepts a table", function()
  assert_tensor(numlua.delete({ 1, 2, 3 }, 2), { 1, 3 })
end)

test("insert accepts a table", function()
  assert_tensor(numlua.insert({ 1, 3 }, 2, 2), { 1, 2, 3 })
end)

test("put accepts a table", function()
  local value = numlua.array({ 1, 2, 3 })
  numlua.put(value, { 2 }, 9)
  assert_tensor(value, { 1, 9, 3 })
end)

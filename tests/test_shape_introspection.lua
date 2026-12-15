--
-- ndim/size/itemsize/nbytes and boolean aliases.
--

local numlua = require("numlua")

test("ndim accepts tables and scalars", function()
  assert_eq(numlua.ndim({ { 1, 2 }, { 3, 4 } }), 2)
  assert_eq(numlua.ndim(5), 0)
end)

test("size accepts tables and axes", function()
  assert_eq(numlua.size({ { 1, 2 }, { 3, 4 } }), 4)
  assert_eq(numlua.size({ { 1, 2 }, { 3, 4 } }, 1), 2)
  assert_eq(numlua.size({ { 1, 2 }, { 3, 4 } }, -1), 2)
end)

test("itemsize reports scalar dtype width", function()
  assert_eq(numlua.itemsize(numlua.array({ 1 }, { dtype = "int32" })), 4)
  assert_eq(numlua.itemsize(numlua.array({ 1 }, { dtype = "bool" })), 1)
  assert_eq(numlua.itemsize({ 1, 2 }), 4)
end)

test("nbytes reports total bytes", function()
  assert_eq(numlua.nbytes(numlua.array({ 1, 2 }, { dtype = "int32" })), 8)
  assert_eq(numlua.nbytes({ { 1, 2 }, { 3, 4 } }), 16)
end)

test("sometrue and alltrue accept tables", function()
  assert_eq(numlua.sometrue({ 0, 1 }):item(), true)
  assert_eq(numlua.alltrue({ 1, 1 }):item(), true)
end)

c=[[1,2],[3,4],[5,6],[7,8]]

b = []

for i in range(int(len(c))):
    for j in range(int(len(c[i]))):
        b.append(c[i][j+1])

print(b)
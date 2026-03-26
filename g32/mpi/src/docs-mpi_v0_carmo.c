#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include <omp.h>
#include <float.h>
#include <mpi.h>
#define MAX_LINE 65536

int c, d, s;
double **matrix;
int initial_doc;
int last_doc;

void read_file(char *file)
{
    FILE *f = fopen(file, "r");

    if (f == NULL)
    {
        printf("Error opening file\n");
        exit(1);
    }

    char line[MAX_LINE];
    int count = 0;

    while (fgets(line, MAX_LINE, f) != NULL)
    {

        if (count == 0)
        {
            char *cab = strtok(line, " ");
            char *doc = strtok(NULL, " ");
            char *sub = strtok(NULL, " ");

            c = atoi(cab);
            d = atoi(doc);
            s = atoi(sub);

            // Coalescent memory allocation
            matrix = malloc(d * sizeof(double *));

            matrix[0] = malloc(d * s * sizeof(double));

            for (int i = 1; i < d; i++)
            {
                matrix[i] = matrix[0] + i * s;
            }
        }
        else
        {
            char *id = strtok(line, " ");
            int id_int = atoi(id);

            for (int i = 0; i < s; i++)
            {
                char *score_s = strtok(NULL, " ");
                double score = atof(score_s);

                matrix[id_int][i] = score;
            }
        }

        count++;
    }

    fclose(f);
}

void new_cab_doc(double cabinet_sub[c][s], int cabinet_doc[d], int *changed)
{
    int local_changed = 0;

    for (int i = initial_doc; i < last_doc + 1; i++)
    {
        double min_dist = DBL_MAX;
        int best_cab = -1;

        for (int j = 0; j < c; j++)
        {
            double dist = 0.0;

            for (int k = 0; k < s; k++)
            {
                double diff = matrix[i][k] - cabinet_sub[j][k];
                dist += diff * diff;
            }

            if (dist < min_dist)
            {
                min_dist = dist;
                best_cab = j;
            }
        }

        if (best_cab != cabinet_doc[i])
        {
            cabinet_doc[i] = best_cab;
            local_changed = 1;
        }
    }
    MPI_Allreduce(&local_changed, changed, 1, MPI_INT, MPI_LOR, MPI_COMM_WORLD);
}

void update_centroids(double cabinet_sub[c][s], int cabinet_doc[d])
{

    int *count_cab = calloc(c, sizeof(int));
    double local_cabinet_sub[c][s];
    int local_count_cab[c];

    memset(local_count_cab, 0, c * sizeof(int));
    memset(local_cabinet_sub, 0, c * s * sizeof(double));

    for (int i = initial_doc; i < last_doc + 1; i++)
    {

        local_count_cab[cabinet_doc[i]]++;

        for (int j = 0; j < s; j++)
        {

            local_cabinet_sub[cabinet_doc[i]][j] += matrix[i][j];
        }
    }

    MPI_Allreduce(local_count_cab, count_cab, c, MPI_INT, MPI_SUM, MPI_COMM_WORLD);
    MPI_Allreduce(local_cabinet_sub, cabinet_sub, c * s, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);

    for (int i = 0; i < c; i++)
    {

        if (count_cab[i] == 0)
        {
            continue;
        }

        double inv = 1.0 / count_cab[i];

        for (int j = 0; j < s; j++)
        {
            cabinet_sub[i][j] *= inv;
        }
    }
    free(count_cab);
}

int main(int argc, char *argv[])
{
    MPI_Init(&argc, &argv);

    int me, nprocs;
    
    MPI_Comm_size(MPI_COMM_WORLD, &nprocs);
    MPI_Comm_rank(MPI_COMM_WORLD, &me);

    if (argc < 2)
    {
        fprintf(stderr, "Usage: %s <input_file>\n", argv[0]);
        exit(1);
    }

    char *file = argv[1];
    double exec_time = 0.0;

    read_file(file);


    MPI_Barrier(MPI_COMM_WORLD);
    exec_time = -MPI_Wtime();

    if (nprocs == 0)
    {
        fprintf(stderr, "No process found \n");
        exit(1);
    }

    // initial document
    initial_doc = me * d / nprocs;

    // last document
    last_doc = ((me + 1) * d) / nprocs - 1;


    

    int *cabinet_doc = malloc(d * sizeof(int));
    double (*cabinet_sub)[s] = calloc(c * s, sizeof(double));

    int changed = 1;

    for (int i = initial_doc; i < last_doc + 1; i++)
    {
        cabinet_doc[i] = i % c;
    }

    update_centroids(cabinet_sub, cabinet_doc);

    while (1)
    {

        new_cab_doc(cabinet_sub, cabinet_doc, &changed);

        if (changed)
        {
            update_centroids(cabinet_sub, cabinet_doc);
        }else
        {
            break;
        }
        
        
    }


    int size = last_doc - initial_doc + 1;
    int *size_total= NULL;
    int *offset = NULL;
    int *global_result = NULL;

    if (me == 0)
    {   
        global_result = malloc(d * sizeof(int));

        size_total = malloc(nprocs * sizeof(int));
        offset = malloc(nprocs * sizeof(int));

        for (int i = 0; i < nprocs; i++)
        {
            offset[i] = i * d / nprocs;
        }
    }

    // if (me == 0)
    // {   
    //     global_result = malloc(d * sizeof(int));

    //     size_total = malloc(nprocs * sizeof(int));
    //     offset = malloc(nprocs * sizeof(int));

    //     for (int i = 0; i < nprocs; i++)
    //     {
    //         offset[i] = i * d / nprocs;
    //         int end = ((i + 1) * d) / nprocs - 1;
    //         size_total[i] = end - offset[i] + 1;
            
    //     }
    // }

    MPI_Gather(&size, 1, MPI_INT, size_total, 1, MPI_INT, 0, MPI_COMM_WORLD);

    MPI_Gather(&initial_doc, 1, MPI_INT, offset, 1, MPI_INT, 0, MPI_COMM_WORLD);

    MPI_Gatherv(cabinet_doc + initial_doc,size,MPI_INT,global_result,size_total,offset,MPI_INT,0,MPI_COMM_WORLD);

    exec_time += MPI_Wtime();
    

    if (me == 0)
    { 
        fprintf(stderr, "%.1fs\n", exec_time);
        FILE *fout = fopen("output.txt", "w");
        for (int i = 0; i < d; i++)
        {   
            //printf("%d\n", cabinet_doc[i]);
            fprintf(fout, "%d\n", global_result[i]);
        }
        fclose(fout);

        free(size_total);
        free(offset);
    }

    MPI_Finalize();


    return 0;
}